#include "SparkStream.h"

#include <windows.h>
#include <winhttp.h>
#include <shlobj.h>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>

using namespace std::chrono_literals;

namespace mrtjam {
namespace {
struct HttpHandle {
  HINTERNET value = nullptr;
  ~HttpHandle() { if (value) WinHttpCloseHandle(value); }
};

[[noreturn]] void fail(const char* context, DWORD code) {
  throw std::runtime_error(std::string(context) + " (" + std::to_string(code) + ")");
}

class Socket {
public:
  Socket() {
    session_.value = WinHttpOpen(L"MRT3 Jam/0.1", WINHTTP_ACCESS_TYPE_NO_PROXY,
                                nullptr, nullptr, 0);
    if (!session_.value) fail("Open WinHTTP", GetLastError());
    WinHttpSetTimeouts(session_.value, 3000, 3000, 3000, 10000);
    connection_.value = WinHttpConnect(session_.value, L"127.0.0.1", 8765, 0);
    if (!connection_.value) fail("Open Spark tunnel", GetLastError());
    HttpHandle request{WinHttpOpenRequest(connection_.value, L"GET", L"/stream", nullptr,
                                         WINHTTP_NO_REFERER, WINHTTP_DEFAULT_ACCEPT_TYPES, 0)};
    if (!request.value ||
        !WinHttpSetOption(request.value, WINHTTP_OPTION_UPGRADE_TO_WEB_SOCKET, nullptr, 0) ||
        !WinHttpSendRequest(request.value, L"Origin: http://127.0.0.1:8765\r\n", static_cast<DWORD>(-1),
                            WINHTTP_NO_REQUEST_DATA, 0, 0, 0) ||
        !WinHttpReceiveResponse(request.value, nullptr))
      fail("Reach Spark on localhost:8765", GetLastError());
    DWORD status = 0, size = sizeof(status);
    if (!WinHttpQueryHeaders(request.value, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                             WINHTTP_HEADER_NAME_BY_INDEX, &status, &size, WINHTTP_NO_HEADER_INDEX))
      fail("Read Spark HTTP status", GetLastError());
    if (status != 101) fail("Spark rejected the upgrade", status);
    socket_.value = WinHttpWebSocketCompleteUpgrade(request.value, 0);
    if (!socket_.value) fail("Upgrade Spark socket", GetLastError());
  }

  void send(void* data, size_t bytes, bool text) {
    const auto type = text ? WINHTTP_WEB_SOCKET_UTF8_MESSAGE_BUFFER_TYPE :
                             WINHTTP_WEB_SOCKET_BINARY_MESSAGE_BUFFER_TYPE;
    const auto error = WinHttpWebSocketSend(socket_.value, type, data, static_cast<DWORD>(bytes));
    if (error != NO_ERROR) fail("Send audio to Spark", error);
  }

  size_t receive(void* buffer, size_t capacity, bool text) {
    size_t used = 0;
    while (used < capacity) {
      DWORD bytes = 0;
      WINHTTP_WEB_SOCKET_BUFFER_TYPE type{};
      const auto error = WinHttpWebSocketReceive(socket_.value, static_cast<char*>(buffer) + used,
                                                 static_cast<DWORD>(capacity - used), &bytes, &type);
      if (error != NO_ERROR) fail("Receive from Spark", error);
      used += bytes;
      if (!text && type == WINHTTP_WEB_SOCKET_UTF8_MESSAGE_BUFFER_TYPE)
        throw std::runtime_error("Spark: " + std::string(static_cast<const char*>(buffer), used));
      if (type == (text ? WINHTTP_WEB_SOCKET_UTF8_MESSAGE_BUFFER_TYPE :
                          WINHTTP_WEB_SOCKET_BINARY_MESSAGE_BUFFER_TYPE))
        return used;
      if (type != (text ? WINHTTP_WEB_SOCKET_UTF8_FRAGMENT_BUFFER_TYPE :
                          WINHTTP_WEB_SOCKET_BINARY_FRAGMENT_BUFFER_TYPE))
        break;
    }
    throw std::runtime_error("Spark disconnected or returned an invalid message");
  }
private:
  HttpHandle session_, connection_, socket_;
};

struct WireBlock {
  uint32_t sequence;
  StereoPacket pcm;
};
static_assert(sizeof(WireBlock) == 7684);

class Take {
public:
  void open() {
    PWSTR music = nullptr;
    if (FAILED(SHGetKnownFolderPath(FOLDERID_Music, KF_FLAG_DEFAULT, nullptr, &music)))
      throw std::runtime_error("Could not find your Music folder");
    const std::filesystem::path directory = std::filesystem::path(music) / L"MRT3 Jam";
    CoTaskMemFree(music);
    std::filesystem::create_directories(directory);
    SYSTEMTIME now{};
    GetLocalTime(&now);
    wchar_t filename[90]{};
    swprintf_s(filename, L"Take-%04d%02d%02d-%02d%02d%02d-%03d.wav",
               now.wYear, now.wMonth, now.wDay, now.wHour, now.wMinute, now.wSecond, now.wMilliseconds);
    file_.open(directory / filename, std::ios::binary | std::ios::trunc);
    if (!file_) throw std::runtime_error("Could not open a WAV in Music/MRT3 Jam");
    bytes_ = 0;
    file_.write("RIFF", 4);
    value<uint32_t>(36);
    file_.write("WAVEfmt ", 8);
    value<uint32_t>(16);
    value<uint16_t>(1);
    value<uint16_t>(2);
    value<uint32_t>(sampleRate);
    value<uint32_t>(sampleRate * 4);
    value<uint16_t>(4);
    value<uint16_t>(16);
    file_.write("data", 4);
    value<uint32_t>(0);
  }
  void append(const StereoPacket& dry, const StereoPacket& wet) {
    StereoPacket mix;
    for (int i = 0; i < samplesPerPacket; ++i)
      mix[i] = static_cast<int16_t>((static_cast<int>(dry[i]) + wet[i]) / 2);
    file_.write(reinterpret_cast<const char*>(mix.data()), sizeof(mix));
    bytes_ += sizeof(mix);
    if (!file_) throw std::runtime_error("Recording write failed");
  }
  ~Take() { close(); }
  void close() {
    if (!file_.is_open()) return;
    file_.seekp(4);
    value<uint32_t>(36 + bytes_);
    file_.seekp(40);
    value<uint32_t>(bytes_);
    file_.close();
  }
private:
  template<class T> void value(T v) { file_.write(reinterpret_cast<const char*>(&v), sizeof(v)); }
  std::ofstream file_;
  uint32_t bytes_ = 0;
};

uint32_t warmUp(Socket& socket, int model) {
  constexpr const char* models[]{"base", "dnb-lora-10", "dnb-lora-full"};
  auto config = std::string("{\"type\":\"start\",\"role\":\"drums\",\"prompts\":[],\"earlyOutput\":true,\"model\":\"")
      + models[std::clamp(model, 0, 2)] + "\"}";
  socket.send(config.data(), config.size(), true);
  for (int i = 0; i < 2; ++i) {
    char reply[2048];
    const auto count = socket.receive(reply, sizeof(reply), true);
    const std::string message(reply, count);
    if (message.find("\"ready\"") != std::string::npos) {
      const auto field = message.find("\"outputLead\"");
      if (field == std::string::npos) break;
      const auto first = message.find_first_of("0123456789", field);
      unsigned lead = 0;
      if (first != std::string::npos &&
          std::from_chars(message.data() + first, message.data() + message.size(), lead).ec == std::errc{} &&
          lead > 0 && lead < slots)
        return lead;
      break;
    }
    if (message.find("\"loading\"") == std::string::npos)
      throw std::runtime_error("Spark: " + message);
  }
  throw std::runtime_error("Spark early-output streaming is required");
}
}

bool BlockQueue::push(const Block& block) {
  auto at = write_.load(std::memory_order_relaxed);
  const auto next = (at + 1) % slots;
  if (next == read_.load(std::memory_order_acquire)) return false;
  blocks_[at] = block;
  write_.store(next, std::memory_order_release);
  return true;
}

bool BlockQueue::pop(Block& block) {
  auto at = read_.load(std::memory_order_relaxed);
  if (at == write_.load(std::memory_order_acquire)) return false;
  block = blocks_[at];
  read_.store((at + 1) % slots, std::memory_order_release);
  return true;
}

SparkStream::~SparkStream() {
  stop();
  if (worker_.joinable()) worker_.join();
}
bool SparkStream::start(StartOptions options) {
  if (phase() != Phase::stopped && phase() != Phase::failed) return false;
  if (worker_.joinable()) worker_.join();
  overflow_ = false;
  rtt_ = 0;
  phase_ = Phase::connecting;
  worker_ = std::thread(&SparkStream::run, this, options, ++nextEpoch_);
  return true;
}
void SparkStream::stop() {
  auto state = phase();
  while (state == Phase::live || state == Phase::connecting) {
    if (phase_.compare_exchange_weak(state, Phase::closing)) break;
  }
  recordRequested_ = false;
}
bool SparkStream::pushCapture(const Block& block) {
  if (capture_.push(block)) return true;
  overflow_ = true;
  return false;
}
std::string SparkStream::message() const {
  std::lock_guard<std::mutex> lock(messageMutex_);
  return message_;
}
void SparkStream::run(StartOptions options, uint32_t epoch) {
  bool error = false;
  {
    std::lock_guard<std::mutex> lock(messageMutex_);
    message_.clear();
  }
  try {
    Socket socket;
    const auto lead = warmUp(socket, options.model);
    lead_.store(lead);
    liveEpoch_.store(epoch);
    auto starting = Phase::connecting;
    phase_.compare_exchange_strong(starting, Phase::live);
    Take take;
    bool recording = false;
    std::array<StereoPacket, slots> alignedWet{};
    Block input;
    while (phase() == Phase::live) {
      if (overflow_) throw std::runtime_error("Audio capture outran the Spark. Restart to resync.");
      if (!capture_.pop(input)) {
        std::this_thread::sleep_for(1ms);
        continue;
      }
      if (input.epoch != epoch) continue;
      const bool requested = recordRequested_.load();
      if (requested != recording) {
        if (requested) take.open();
        else take.close();
        recording = requested;
      }
      WireBlock wire{input.sequence, input.pcm};
      const auto start = std::chrono::steady_clock::now();
      socket.send(&wire, sizeof(wire), false);
      if (socket.receive(&wire, sizeof(wire), false) != sizeof(wire) || wire.sequence != input.sequence)
        throw std::runtime_error("Spark returned an out-of-sequence audio block");
      auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(
          std::chrono::steady_clock::now() - start).count();
      rtt_ = static_cast<int>(elapsed / 100);
      const uint32_t target = input.sequence + lead;
      playback_.push({epoch, target, wire.pcm});
      alignedWet[target % slots] = wire.pcm;
      if (recording) take.append(input.pcm, alignedWet[input.sequence % slots]);
    }
  } catch (const std::exception& e) {
    if (phase() != Phase::closing) {
      std::lock_guard<std::mutex> lock(messageMutex_);
      message_ = e.what();
      error = true;
    }
  }
  liveEpoch_ = 0;
  recordRequested_ = false;
  phase_ = error ? Phase::failed : Phase::stopped;
}
}
