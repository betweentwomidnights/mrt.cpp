#include "transcribe.h"

#include "wav.h"
#include "yyjson.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <random>
#include <stdexcept>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <spawn.h>
#include <sys/wait.h>
extern char ** environ;
#endif

namespace mrt {
namespace {

constexpr double grid = 4;  // Steps to a beat.

// Runs a program without a shell and waits for it.
void run(const std::vector<std::filesystem::path> & args) {
    const auto name = args.front().filename().string();
#ifdef _WIN32
    // Quoted by the rules the C runtime splits a command line with.
    std::wstring command;
    for (const auto & arg : args) {
        if (!command.empty()) command += L' ';
        command += L'"';
        std::size_t slashes = 0;
        for (const wchar_t c : arg.wstring()) {
            if (c == L'\\') { ++slashes; continue; }
            command.append(c == L'"' ? 2 * slashes + 1 : slashes, L'\\');
            slashes = 0;
            command += c;
        }
        command.append(2 * slashes, L'\\');
        command += L'"';
    }
    // The job ends the transcriber with the server, so it cannot outlive it on the GPU.
    struct Handle { HANDLE value; ~Handle() { if (value) CloseHandle(value); } };
    const Handle job{CreateJobObjectW(nullptr, nullptr)};
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
    limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    if (!job.value || !SetInformationJobObject(job.value, JobObjectExtendedLimitInformation, &limits, sizeof(limits))) {
        throw std::runtime_error("could not prepare " + name);
    }
    STARTUPINFOW startup{};
    startup.cb = sizeof(startup);
    PROCESS_INFORMATION child{};
    if (!CreateProcessW(nullptr, command.data(), nullptr, nullptr, TRUE, CREATE_SUSPENDED, nullptr, nullptr, &startup, &child)) {
        throw std::runtime_error("could not start " + name + ": error " + std::to_string(GetLastError()));
    }
    const Handle process{child.hProcess}, thread{child.hThread};
    if (!AssignProcessToJobObject(job.value, process.value) || ResumeThread(thread.value) == static_cast<DWORD>(-1)) {
        TerminateProcess(process.value, 1);
        throw std::runtime_error("could not run " + name);
    }
    DWORD status = 1;
    WaitForSingleObject(process.value, INFINITE);
    const bool done = GetExitCodeProcess(process.value, &status) && status == 0;
#else
    std::vector<std::string> text;
    for (const auto & arg : args) text.push_back(arg.string());
    std::vector<char *> argv;
    for (auto & arg : text) argv.push_back(arg.data());
    argv.push_back(nullptr);
    pid_t child;
    if (const int error = posix_spawnp(&child, argv.front(), nullptr, nullptr, argv.data(), environ)) {
        throw std::runtime_error("could not start " + name + ": error " + std::to_string(error));
    }
    int status = 0;
    pid_t waited;
    do waited = waitpid(child, &status, 0); while (waited < 0 && errno == EINTR);
    const bool done = waited == child && WIFEXITED(status) && WEXITSTATUS(status) == 0;
#endif
    if (!done) throw std::runtime_error(name + " failed");
}

// A new folder that goes when it is done with.
class ScratchFolder {
public:
    ScratchFolder() {
        std::random_device random;
        for (int tries = 0; tries < 16; ++tries) {
            path_ = std::filesystem::temp_directory_path() / ("darius-transcribe-" + std::to_string(random()));
            if (std::filesystem::create_directory(path_)) return;
        }
        throw std::runtime_error("could not create a temporary folder");
    }
    ~ScratchFolder() {
        std::error_code ignored;
        std::filesystem::remove_all(path_, ignored);
    }
    ScratchFolder(const ScratchFolder &) = delete;
    ScratchFolder & operator=(const ScratchFolder &) = delete;
    std::filesystem::path operator/(const char * name) const { return path_ / name; }

private:
    std::filesystem::path path_;
};

// Notes as heard, in seconds, snapped onto the grid without doubling any.
class Lane {
public:
    Lane(double bpm, double seconds) : beats_(bpm / 60), end_(seconds * bpm / 60) {}

    void add(double start, double end, int pitch) {
        if (!std::isfinite(start) || !std::isfinite(end) || pitch < 0 || pitch >= note_count) return;
        const double from = std::max(std::round(start * beats_ * grid), 0.0);
        if (from / grid >= end_) return;
        auto & length = notes_[{from, pitch}];
        length = std::max({length, std::round(end * beats_ * grid) - from, 1.0});
    }

    std::vector<BeatNote> notes() const {
        std::vector<BeatNote> result;
        for (const auto & [at, length] : notes_) {
            const double beat = at.first / grid;
            result.push_back({beat, std::min(length / grid, end_ - beat), at.second});
        }
        return result;
    }

private:
    double beats_, end_;
    std::map<std::pair<double, int>, double> notes_;
};

}  // namespace

bool Transcriber::available() const {
    const auto file = [](const std::filesystem::path & path) {
        std::error_code ignored;
        return !path.empty() && std::filesystem::is_regular_file(path, ignored) && std::filesystem::file_size(path, ignored) > 0;
    };
    return file(program) && file(model);
}

std::vector<int> chord_pitches(std::string_view name) {
    constexpr std::array<std::string_view, 12> roots{{"C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"}};
    static const std::map<std::string_view, std::vector<int>> qualities{
        {"maj", {0, 4, 7}}, {"min", {0, 3, 7}}, {"dim", {0, 3, 6}}, {"aug", {0, 4, 8}},
        {"maj7", {0, 4, 7, 11}}, {"min7", {0, 3, 7, 10}}, {"7", {0, 4, 7, 10}}, {"hdim7", {0, 3, 6, 10}},
        {"dim7", {0, 3, 6, 9}}, {"minmaj7", {0, 3, 7, 11}}, {"sus2", {0, 2, 7}}, {"sus4", {0, 5, 7}},
        {"sus4(b7)", {0, 5, 7, 10}}, {"maj6", {0, 4, 7, 9}}, {"min6", {0, 3, 7, 9}}};
    static const std::map<std::string_view, int> basses{{"2", 2}, {"b3", 3}, {"3", 4}, {"5", 7}, {"b7", 10}, {"7", 11}};

    const auto colon = name.find(':');
    if (colon == name.npos) return {};  // "N" is no chord.
    const auto root = std::find(roots.begin(), roots.end(), name.substr(0, colon));
    auto rest = name.substr(colon + 1);
    const auto slash = rest.find('/');
    const auto quality = qualities.find(rest.substr(0, slash));
    if (root == roots.end() || quality == qualities.end()) return {};
    const int low = static_cast<int>(root - roots.begin());
    int bass = 0;
    if (slash != rest.npos) {
        if (const auto found = basses.find(rest.substr(slash + 1)); found != basses.end()) bass = found->second;
    }
    // A bass note under the chord, where yue2.cpp's own MIDI puts them.
    std::vector<int> pitches{36 + (low + bass) % 12};
    for (const int interval : quality->second) pitches.push_back(48 + low + interval);
    return pitches;
}

Transcription place_events(std::string_view json, double bpm, double seconds) {
    const std::unique_ptr<yyjson_doc, decltype(&yyjson_doc_free)> doc(yyjson_read(json.data(), json.size(), 0), yyjson_doc_free);
    auto * events = doc ? yyjson_obj_get(yyjson_doc_get_root(doc.get()), "events") : nullptr;
    if (!yyjson_is_arr(events)) throw std::runtime_error("the transcriber wrote no events");
    const auto real = [](yyjson_val * object, const char * key) {
        auto * value = yyjson_obj_get(object, key);
        return yyjson_is_num(value) ? yyjson_get_num(value) : std::nan("");
    };

    Lane melody(bpm, seconds), chords(bpm, seconds);
    std::map<double, std::string_view> names;
    size_t index, count;
    yyjson_val * event;
    yyjson_arr_foreach(events, index, count, event) {
        const double start = real(event, "time_seconds");
        if (!std::isfinite(start)) continue;
        if (const char * chord = yyjson_get_str(yyjson_obj_get(event, "chord")); chord && *chord) names[start] = chord;
        size_t at, notes;
        yyjson_val * note;
        yyjson_arr_foreach(yyjson_obj_get(event, "notes"), at, notes, note) {
            auto * pitch = yyjson_obj_get(note, "pitch");
            if (yyjson_is_int(pitch)) melody.add(start, real(note, "end_time_seconds"), yyjson_get_int(pitch));
        }
    }
    // A chord lasts until the next. SheetSage2 names it again in each bar.
    for (auto name = names.begin(); name != names.end(); ++name) {
        const auto next = std::next(name);
        for (const int pitch : chord_pitches(name->second)) {
            chords.add(name->first, next == names.end() ? seconds : next->first, pitch);
        }
    }
    return {melody.notes(), chords.notes()};
}

Transcription transcribe(const Transcriber & transcriber, const std::vector<float> & stereo, double bpm) {
    const ScratchFolder folder;
    const auto audio = folder / "audio.wav", events = folder / "events.json";
    write_wav_48k(audio, stereo);
    std::vector<std::filesystem::path> args{transcriber.program, "--model", transcriber.model, "--audio", audio,
                                            "--output", folder / "score.abc", "--events", events, "--full"};
    if (transcriber.cpu) args.insert(args.end(), {"--device", "cpu"});
    run(args);
    std::ifstream file(events, std::ios::binary);
    const std::string json{std::istreambuf_iterator<char>(file), {}};
    return place_events(json, bpm, static_cast<double>(stereo.size() / 2) / 48000);
}

}  // namespace mrt
