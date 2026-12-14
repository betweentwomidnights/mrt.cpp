#include "SparkStream.h"
#include "LocalStream.h"

#include <windows.h>
#include <winhttp.h>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <exception>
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
  explicit Socket(uint16_t port) {
    session_.value = WinHttpOpen(L"MRTIPlug2Demo", WINHTTP_ACCESS_TYPE_NO_PROXY,
                                nullptr, nullptr, 0);
    if (!session_.value) fail("Open WinHTTP", GetLastError());
    WinHttpSetTimeouts(session_.value, 3000, 3000, 3000, 10000);
    connection_.value = WinHttpConnect(session_.value, L"127.0.0.1", port, 0);
    if (!connection_.value) fail("Open loopback connection", GetLastError());
    HttpHandle request{WinHttpOpenRequest(connection_.value, L"GET", L"/stream", nullptr,
                                         WINHTTP_NO_REFERER, WINHTTP_DEFAULT_ACCEPT_TYPES, 0)};
    const auto origin = L"Origin: http://127.0.0.1:" + std::to_wstring(port) + L"\r\n";
    if (!request.value ||
        !WinHttpSetOption(request.value, WINHTTP_OPTION_UPGRADE_TO_WEB_SOCKET, nullptr, 0) ||
        !WinHttpSendRequest(request.value, origin.c_str(), static_cast<DWORD>(-1),
                            WINHTTP_NO_REQUEST_DATA, 0, 0, 0) ||
        !WinHttpReceiveResponse(request.value, nullptr))
      fail("Reach the MRT server", GetLastError());
    DWORD status = 0, size = sizeof(status);
    if (!WinHttpQueryHeaders(request.value, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                             WINHTTP_HEADER_NAME_BY_INDEX, &status, &size, WINHTTP_NO_HEADER_INDEX))
      fail("Read MRT server HTTP status", GetLastError());
    if (status != 101) fail("MRT server rejected the upgrade", status);
    socket_.value = WinHttpWebSocketCompleteUpgrade(request.value, 0);
    if (!socket_.value) fail("Upgrade MRT server socket", GetLastError());
  }

  void shutdown() {
    WinHttpWebSocketShutdown(socket_.value, WINHTTP_WEB_SOCKET_SUCCESS_CLOSE_STATUS, nullptr, 0);
  }

  void send(void* data, size_t bytes, bool text) {
    const auto type = text ? WINHTTP_WEB_SOCKET_UTF8_MESSAGE_BUFFER_TYPE :
                             WINHTTP_WEB_SOCKET_BINARY_MESSAGE_BUFFER_TYPE;
    const auto error = WinHttpWebSocketSend(socket_.value, type, data, static_cast<DWORD>(bytes));
    if (error != NO_ERROR) fail("Send audio to MRT server", error);
  }

  size_t receive(void* buffer, size_t capacity, bool text) {
    size_t used = 0;
    while (used < capacity) {
      DWORD bytes = 0;
      WINHTTP_WEB_SOCKET_BUFFER_TYPE type{};
      const auto error = WinHttpWebSocketReceive(socket_.value, static_cast<char*>(buffer) + used,
                                                 static_cast<DWORD>(capacity - used), &bytes, &type);
      if (error != NO_ERROR) fail("Receive from MRT server", error);
      used += bytes;
      if (!text && type == WINHTTP_WEB_SOCKET_UTF8_MESSAGE_BUFFER_TYPE)
        throw std::runtime_error("MRT server: " + std::string(static_cast<const char*>(buffer), used));
      if (type == (text ? WINHTTP_WEB_SOCKET_UTF8_MESSAGE_BUFFER_TYPE :
                          WINHTTP_WEB_SOCKET_BINARY_MESSAGE_BUFFER_TYPE))
        return used;
      if (type != (text ? WINHTTP_WEB_SOCKET_UTF8_FRAGMENT_BUFFER_TYPE :
                          WINHTTP_WEB_SOCKET_BINARY_FRAGMENT_BUFFER_TYPE))
        break;
    }
    throw std::runtime_error("MRT server disconnected or returned an invalid message");
  }
private:
  HttpHandle session_, connection_, socket_;
};

struct WireBlock {
  uint32_t sequence;
  StereoPacket pcm;
};
static_assert(sizeof(WireBlock) == 7684);

struct TimedReply {
  WireBlock audio;
  std::array<uint32_t, 3> previousTick;
  uint32_t sparkQueueUs;
  uint32_t sparkExchangeUs;
};
static_assert(sizeof(TimedReply) == sizeof(WireBlock) + 20);

using Clock = std::chrono::steady_clock;

int64_t nowUs() {
  return std::chrono::duration_cast<std::chrono::microseconds>(Clock::now().time_since_epoch()).count();
}

std::string quoteJson(const std::string& text) {
  constexpr char hex[] = "0123456789abcdef";
  std::string result = "\"";
  for (unsigned char c : text) {
    if (c == '"' || c == '\\') result += '\\';
    if (c < 32) {
      result += "\\u00";
      result += hex[c >> 4];
      result += hex[c & 15];
    } else result += static_cast<char>(c);
  }
  return result + '"';
}

std::string number(float value) {
  char text[32];
  const auto end = std::to_chars(text, text + sizeof(text), value).ptr;
  return std::string(text, end);
}

// JSON members for a start or controls message, without braces.
std::string controlsJson(const SoundControls& controls) {
  return "\"temperature\":" + number(controls.temperature) + ",\"topK\":" + std::to_string(controls.topK) +
         ",\"styleGuidance\":" + number(controls.styleGuidance) + ",\"audioGuidance\":" +
         number(controls.audioGuidance) + ",\"roleGuidance\":" + number(controls.roleGuidance);
}

bool readyFlag(const std::string& message, const char* name) {
  const auto field = message.find(name);
  if (field == std::string::npos) return false;
  const auto colon = message.find(':', field);
  if (colon == std::string::npos) return false;
  const auto value = message.find_first_not_of(" \t\r\n", colon + 1);
  return value != std::string::npos && message.compare(value, 4, "true") == 0;
}

struct Session {
  uint32_t lead = 0;
  bool controls = false;
};

Session warmUp(Socket& socket, StartOptions options, const std::string& styles) {
  constexpr const char* models[]{"base", "dnb-lora-10", "dnb-lora-full"};
  constexpr const char* roles[]{"bass", "drums", "other", "bass+drums", "bass+other", "drums+other", "bass+drums+other"};
  auto config = std::string("{\"type\":\"start\",\"prompts\":[],\"earlyOutput\":true,\"model\":\"")
      + models[std::clamp(options.model, 0, 2)] + "\",\"role\":\"" + roles[std::clamp(options.role, 0, 6)] + '"';
  if (options.liveStyles) config += ",\"styles\":" + styles;
  config += ',' + controlsJson(options.controls);
  if (!options.traceCsv.empty()) config += ",\"timing\":true";
  config += '}';
  socket.send(config.data(), config.size(), true);
  for (int i = 0; i < 2; ++i) {
    char reply[2048];
    const auto count = socket.receive(reply, sizeof(reply), true);
    const std::string message(reply, count);
    if (message.find("\"ready\"") != std::string::npos) {
      if (options.liveStyles && !readyFlag(message, "\"liveStyles\""))
        throw std::runtime_error("Update the MRT server to use live styles");
      if (!options.traceCsv.empty() && !readyFlag(message, "\"timing\""))
        throw std::runtime_error("Update the MRT server to capture block timings");
      const auto field = message.find("\"outputLead\"");
      if (field == std::string::npos) break;
      const auto first = message.find_first_of("0123456789", field);
      unsigned lead = 0;
      if (first != std::string::npos &&
          std::from_chars(message.data() + first, message.data() + message.size(), lead).ec == std::errc{} &&
          lead > 0 && lead < slots)
        return {lead, readyFlag(message, "\"controls\"")};
      break;
    }
    if (message.find("\"loading\"") == std::string::npos)
      throw std::runtime_error("MRT server: " + message);
  }
  throw std::runtime_error("The MRT server must support early-output streaming");
}
}

uint16_t configuredLoopbackPort() {
  char value[6];
  const auto length = GetEnvironmentVariableA("MRT_JAM_PORT", value, sizeof(value));
  if (!length) return defaultLoopbackPort;
  if (length >= sizeof(value)) return 0;
  uint16_t port = 0;
  const auto end = value + length;
  const auto parsed = std::from_chars(value, end, port);
  return parsed.ec == std::errc{} && parsed.ptr == end ? port : 0;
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
  blockTime_ = 0;
  traceEnabled_ = !options.traceCsv.empty();
  phase_ = Phase::connecting;
  worker_ = std::thread(&SparkStream::run, this, options);
  return true;
}
void SparkStream::stop() {
  auto state = phase();
  while (state == Phase::live || state == Phase::connecting || state == Phase::reconnecting) {
    if (phase_.compare_exchange_weak(state, Phase::closing)) break;
  }
}
void SparkStream::setStyles(const LivePrompts& prompts) {
  std::lock_guard<std::mutex> lock(stylesMutex_);
  styles_ = prompts;
  ++styleRevision_;
}

void SparkStream::setControls(const SoundControls& controls) {
  std::lock_guard<std::mutex> lock(controlsMutex_);
  if (controls == controls_) return;
  controls_ = controls;
  ++controlsRevision_;
}

SoundControls SparkStream::controls(uint64_t& revision) {
  std::lock_guard<std::mutex> lock(controlsMutex_);
  revision = controlsRevision_.load();
  return controls_;
}

LivePrompts SparkStream::styles(uint64_t& revision) {
  std::lock_guard<std::mutex> lock(stylesMutex_);
  revision = styleRevision_.load();
  return styles_;
}

std::string SparkStream::styleJson(uint64_t& revision) {
  const auto prompts = styles(revision);
  std::string json = "[";
  for (const auto& prompt : prompts) {
    if (prompt.text.empty()) continue;
    if (json.size() > 1) json += ',';
    const auto weight = std::clamp(prompt.weight, 0, 100);
    const auto decimal = weight == 100 ? "1" : "0." + std::to_string(100 + weight).substr(1);
    json += "{\"text\":" + quoteJson(prompt.text) + ",\"weight\":" + decimal + '}';
  }
  return json + ']';
}

bool SparkStream::pushCapture(Block& block) {
  if (traceEnabled_) block.capturedAtUs = nowUs();
  latestCapture_ = (static_cast<uint64_t>(block.epoch) << 32) | block.sequence;
  return capture_.push(block);
}
std::string SparkStream::message() const {
  std::lock_guard<std::mutex> lock(messageMutex_);
  return message_;
}

uint32_t SparkStream::beginSession(uint32_t lead) {
  const auto epoch = ++nextEpoch_;
  Block stale;
  while (capture_.pop(stale)) {}
  lead_ = lead;
  liveEpoch_ = epoch;
  auto starting = phase();
  if (starting == Phase::closing || !phase_.compare_exchange_strong(starting, Phase::live)) return 0;
  return epoch;
}

void SparkStream::runLocal(const StartOptions& options, std::ofstream& trace) {
  const bool timed = trace.is_open();
  if (timed)
    trace << "epoch,input_sequence,playback_sequence,capture_to_reply_us,processing_us,"
             "encode_us,transformer_us,decode_us,filled_with_silence,style_changed\n";
  try {
    uint64_t sentStyle = 0, sentControls = 0;
    auto startOptions = options;
    startOptions.controls = controls(sentControls);
    LocalStream engine(startOptions, options.liveStyles ? styles(sentStyle) : LivePrompts{});
    constexpr auto lead = MRT_STREAM_LEAD_V1;
    const auto epoch = beginSession(lead);
    uint32_t sequence = 0;
    auto process = [&](const Block& input, bool silent, bool changedStyle) {
      const auto start = nowUs();
      const auto target = input.sequence + lead;
      const auto pcm = engine.reply();
      const auto latest = latestCapture_.load();
      if ((latest >> 32) != epoch || static_cast<uint32_t>(latest) - input.sequence < lead)
        playback_.push({epoch, target, pcm});
      const auto repliedAt = nowUs();
      mrt_stream_timing_v1 timing{sizeof(timing)};
      engine.advance(input.pcm, timed ? &timing : nullptr);
      const auto elapsed = nowUs() - start;
      blockTime_ = static_cast<int>(elapsed / 100);
      if (timed) {
        trace << epoch << ',' << input.sequence << ',' << target << ',';
        if (!silent) trace << repliedAt - input.capturedAtUs;
        trace << ',' << elapsed << ',' << timing.encode_us << ',' << timing.generate_us << ','
              << timing.decode_us << ',' << silent << ',' << changedStyle << '\n';
      }
    };
    Block input;
    while (epoch && phase() == Phase::live) {
      if (!capture_.pop(input)) {
        std::this_thread::sleep_for(1ms);
        continue;
      }
      if (input.epoch != epoch || input.sequence - sequence > UINT32_MAX / 2) continue;
      // Keep the model and the playout clock aligned when the capture queue loses a block.
      while (sequence != input.sequence && phase() == Phase::live) process({epoch, sequence++}, true, false);
      if (phase() != Phase::live) break;
      if (options.liveStyles && styleRevision_ != sentStyle) engine.setStyles(styles(sentStyle));
      if (controlsRevision_ != sentControls) engine.setControls(controls(sentControls));
      bool changedStyle = false;
      if (auto notice = engine.applyStyles()) {
        changedStyle = notice->empty();
        std::lock_guard<std::mutex> lock(messageMutex_);
        message_ = std::move(*notice);
      }
      process(input, false, changedStyle);
      ++sequence;
    }
  } catch (const std::exception& error) {
    {
      std::lock_guard<std::mutex> lock(messageMutex_);
      message_ = error.what();
    }
    liveEpoch_ = 0;
    auto state = phase();
    if ((state == Phase::connecting || state == Phase::live) && phase_.compare_exchange_strong(state, Phase::failed)) return;
  }
  liveEpoch_ = 0;
  phase_ = Phase::stopped;
}

void SparkStream::run(StartOptions options) {
  {
    std::lock_guard<std::mutex> lock(messageMutex_);
    message_.clear();
  }
  std::ofstream trace;
  const bool timed = !options.traceCsv.empty();
  if (timed) {
    std::error_code error;
    if (std::filesystem::exists(options.traceCsv, error)) {
      std::lock_guard<std::mutex> lock(messageMutex_);
      message_ = "Timing CSV already exists. Choose a new file.";
      phase_ = Phase::failed;
      return;
    }
    trace.open(options.traceCsv);
    if (!trace) {
      std::lock_guard<std::mutex> lock(messageMutex_);
      message_ = "Could not open timing CSV";
      phase_ = Phase::failed;
      return;
    }
  }
  if (!options.localRuntime.empty()) {
    runLocal(options, trace);
    return;
  }
  if (timed)
    trace << "epoch,input_sequence,wire_sequence,playback_sequence,client_queue_us,round_trip_us,"
             "spark_queue_us,spark_exchange_us,outside_spark_us,deadline_us,slack_us,"
             "previous_encode_us,previous_transformer_us,previous_decode_us\n";
  while (phase() != Phase::closing) {
    try {
      Socket socket(options.port);
      uint64_t sentStyle = 0, sentControls = 0;
      const auto styles = options.liveStyles ? styleJson(sentStyle) : std::string{};
      auto startOptions = options;
      startOptions.controls = controls(sentControls);
      const auto session = warmUp(socket, startOptions, styles);
      const auto lead = session.lead;
      const auto epoch = beginSession(lead);
      if (!epoch) break;

      // Keep transmitting in order while earlier blocks are in flight.
      constexpr uint32_t window = 8;
      struct Pending {
        std::atomic<int64_t> capturedAtUs{0};
        std::atomic<int64_t> sentAtUs{0};
        std::atomic<uint32_t> inputSequence{0};
      };
      std::array<Pending, window> pending;
      std::atomic<uint32_t> received{0};
      std::atomic<bool> exchanging{true};
      std::exception_ptr sendError, receiveError;
      std::thread sender([&] {
        uint32_t sent = 0;
        Block input;
        auto nextStyle = Clock::now(), nextControls = Clock::now();
        try {
          while (exchanging && phase() == Phase::live) {
            if (options.liveStyles && styleRevision_ != sentStyle && Clock::now() >= nextStyle) {
              auto message = "{\"type\":\"style\",\"styles\":" + styleJson(sentStyle) + '}';
              socket.send(message.data(), message.size(), true);
              nextStyle = Clock::now() + 80ms;
            }
            // Servers that predate live controls would end the stream on this message.
            if (session.controls && controlsRevision_ != sentControls && Clock::now() >= nextControls) {
              auto message = "{\"type\":\"controls\"," + controlsJson(controls(sentControls)) + '}';
              socket.send(message.data(), message.size(), true);
              nextControls = Clock::now() + 40ms;
            }
            if (sent - received.load() >= window || !capture_.pop(input)) {
              std::this_thread::sleep_for(1ms);
              continue;
            }
            if (input.epoch != epoch) continue;
            // Catch up after a stall without tearing down MRT3 or shifting its output timeline.
            const auto latest = latestCapture_.load();
            if ((latest >> 32) == epoch && static_cast<uint32_t>(latest) - input.sequence > 2) continue;
            WireBlock wire{sent, input.pcm};
            pending[sent % window].inputSequence = input.sequence;
            pending[sent % window].capturedAtUs = input.capturedAtUs;
            pending[sent % window].sentAtUs = nowUs();
            socket.send(&wire, sizeof(wire), false);
            ++sent;
          }
        } catch (...) {
          sendError = std::current_exception();
        }
        socket.shutdown();
      });

      uint32_t sequence = 0;
      try {
        while (phase() == Phase::live) {
          TimedReply reply;
          const auto bytes = timed ? sizeof(reply) : sizeof(reply.audio);
          if (socket.receive(&reply, bytes, false) != bytes || reply.audio.sequence != sequence)
            throw std::runtime_error("MRT server returned an out-of-sequence audio block");
          const auto& request = pending[sequence % window];
          const auto sent = request.sentAtUs.load();
          const auto captured = request.capturedAtUs.load();
          const auto elapsed = nowUs() - sent;
          blockTime_ = static_cast<int>(elapsed / 100);
          const auto inputSequence = request.inputSequence.load();
          const auto target = inputSequence + lead;
          playback_.push({epoch, target, reply.audio.pcm});
          received.store(++sequence);
          if (timed && trace) {
            const auto queue = sent - captured;
            const auto outside = elapsed - reply.sparkQueueUs - reply.sparkExchangeUs;
            const auto budget = static_cast<int64_t>(lead - 1) * framesPerPacket * 1000000 / sampleRate;
            trace << epoch << ',' << inputSequence << ',' << reply.audio.sequence << ',' << target << ','
                  << queue << ',' << elapsed << ',' << reply.sparkQueueUs << ',' << reply.sparkExchangeUs << ','
                  << outside << ',' << budget << ',' << budget - queue - elapsed;
            for (const auto time : reply.previousTick) trace << ',' << time;
            trace << '\n';
          }
        }
      } catch (...) {
        receiveError = std::current_exception();
      }
      exchanging = false;
      sender.join();
      if (phase() == Phase::closing) break;
      if (sendError) std::rethrow_exception(sendError);
      if (receiveError) std::rethrow_exception(receiveError);
    } catch (const std::exception& e) {
      std::lock_guard<std::mutex> lock(messageMutex_);
      message_ = e.what();
    }

    auto state = phase();
    if (state == Phase::connecting && phase_.compare_exchange_strong(state, Phase::failed)) return;
    if (state == Phase::live) phase_.compare_exchange_strong(state, Phase::reconnecting);
    for (int tick = 0; tick < 25 && phase() == Phase::reconnecting; ++tick) {
      std::this_thread::sleep_for(20ms);
    }
  }
  liveEpoch_ = 0;
  phase_ = Phase::stopped;
}
}
