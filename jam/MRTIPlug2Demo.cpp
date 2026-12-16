#include "MRTIPlug2Demo.h"
#include "IPlug_include_in_plug_src.h"
#include "IControls.h"
#include "GaryControls.h"
#include "Platform.h"

#include <algorithm>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace iplug;
using namespace igraphics;
using namespace mrtjam;

namespace {
enum Tags { kStatus = 1, kTransport, kRecord, kMeter, kRoleControl, kAddStyle, kStyleHelp, kFooter,
            kModelStatus, kModelProgress, kDownload, kQuantControl, kDeviceControl, kPresetName, kSound,
            kRows = kSound + (kTopK - kStyleGuidance + 1) };
enum RowControl { kPromptField, kWeightSlider, kDice, kRemoveStyle, kRowControls };
using Text = ITextControl;
#if defined(VST3_API)
// The host owns devices and mixing. The plug-in passes its track through,
// and MRT3 hears either that track or the sidechain.
constexpr bool hostedPlugin = true;
#else
constexpr bool hostedPlugin = false;
#endif
#if defined(MRT_JAM_EMBEDDED)
constexpr bool embedded = true;
#else
constexpr bool embedded = false;
#endif
// Version 2 adds the preset's name and baseline after the style rows.
// Version 3 saves the parameters in their current order.
constexpr int stateVersion = 3;

// Layout, in points. The window grows by one row pitch for each style prompt.
// The embedded app adds a strip for its models and device under the status.
constexpr float left = 24, right = PLUG_WIDTH - 24, gutter = 12;
constexpr float strip = embedded ? 62 : 0;
constexpr float stylesTop = 411 + strip, rowsTop = 450 + strip, rowPitch = 40, rowHeight = 30;

int rowTag(int row, RowControl control) { return kRows + row * kRowControls + control; }

// Column index of count equal columns between left and right.
IRECT column(float top, float bottom, int count, int index) {
  const float width = (right - left - gutter * (count - 1)) / count;
  const float x = left + index * (width + gutter);
  return IRECT(x, top, x + width, bottom);
}

template <class Control> Control* at(const IRECT& bounds, Control* control) {
  control->SetTargetAndDrawRECTs(bounds);
  return control;
}

float windowHeight(int visibleRows) { return rowsTop + rowPitch * visibleRows + 30; }

std::filesystem::path tracePath() {
  const auto directory = environmentPath("MRT_JAM_TRACE_DIR");
  if (directory.empty()) return {};
  const auto stamp = std::chrono::system_clock::now().time_since_epoch().count();
  return directory / ("mrt-timing-" + std::to_string(stamp) + ".csv");
}

std::filesystem::path takesDirectory() {
  try {
    return musicDirectory() / PLUG_NAME;
  } catch (const std::exception&) {
    return {};
  }
}

// Settings are matched by name in lower case, so "Top-k" is "top-k" in a preset.
std::string presetKey(const char* name) {
  std::string key = name ? name : "";
  std::transform(key.begin(), key.end(), key.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return key;
}
std::string presetKey(const std::string& name) { return presetKey(name.c_str()); }

// A thin red bar for download progress.
class ProgressBar : public IControl {
public:
  ProgressBar() : IControl(IRECT()) { SetIgnoreMouse(true); }
  void SetProgress(float progress) {
    if (std::abs(progress - progress_) < .001f) return;
    progress_ = progress;
    SetDirty(false);
  }
  void Draw(IGraphics& g) override {
    const IRECT bar(mRECT.L, mRECT.MH() - 2.f, mRECT.R, mRECT.MH() + 2.f);
    g.FillRoundRect(gary::FrameSoft(), bar, 2.f);
    if (progress_ > 0) g.FillRoundRect(gary::Red(), IRECT(bar.L, bar.T, bar.L + bar.W() * progress_, bar.B), 2.f);
  }
private:
  float progress_ = 0.f;
};

class PromptField : public IEditableTextControl {
public:
  PromptField(const char* initial, std::function<void(const char*)> change)
      : IEditableTextControl(IRECT(), initial, gary::Label(13.f, COLOR_WHITE).WithTEColors(gary::PanelDark(), COLOR_WHITE)),
        change_(std::move(change)) {
    SetTextEntryLength(280);
    SetTooltip("Type a style, instrument, mood, or genre");
  }

  void Draw(IGraphics& g) override {
    using namespace gary;
    g.FillRoundRect(ButtonFill(), mRECT, 3.f);
    g.DrawRoundRect(GetMouseIsOver() ? Red() : Frame(), mRECT, 3.f);
    const auto body = mRECT.GetReducedFromLeft(9).GetReducedFromRight(8);
    const bool empty = !*GetStr();
    const IText text = mText.WithFGColor(empty ? TextDim() : COLOR_WHITE);
    g.DrawText(text, empty ? "type a prompt" : FitText(g, text, GetStr(), body.W()).c_str(), body);
  }

  void OnMouseDown(float, float, const IMouseMod&) override {
    GetUI()->CreateTextEntry(*this, mText, mRECT.GetReducedFromLeft(5), GetStr());
  }

  void OnTextEntryCompletion(const char* str, int) override {
    SetStr(str);
    SetDirty(false);
    change_(str);
  }

private:
  std::function<void(const char*)> change_;
};
}

MRTIPlug2Demo::MRTIPlug2Demo(const InstanceInfo& info) : Plugin(info, MakeConfig(kParams, 1)) {
  GetParam(kModel)->InitEnum("Checkpoint", 0, {"MRT3 base", "DnB LoRA 10%", "DnB LoRA full"});
  if (hostedPlugin) GetParam(kGuitarInput)->InitEnum("Channels", 2, {"Left", "Right", "Stereo"});
  else GetParam(kGuitarInput)->InitEnum("Input", 1, {"Input 1", "Input 2", "Stereo"});
  GetParam(kDelay)->InitEnum("Extra delay", 0, {"0 ms", "40 ms"});
  // In the plug-in, dry is the level of the track passing through. In the app
  // it is the monitor level of the guitar, which a direct monitor usually covers.
  GetParam(kDry)->InitDouble("Dry", hostedPlugin ? 100. : 0., 0., 100., 1., "%");
  GetParam(kWet)->InitDouble("Accompaniment", 70., 0., 100., 1., "%");
  GetParam(kRole)->InitEnum("Role", 1, {"Bass", "Drums", "Other", "Bass + drums", "Bass + other", "Drums + other", "All parts"});
  for (int i = 0; i < maxStyles; ++i) {
    const auto name = "Style weight " + std::to_string(i + 1);
    GetParam(kStyleWeight + i)->InitInt(name.c_str(), 100, 0, 100, "%");
  }
  // A quiet source reaches the codec as quiet audio. Raise it until the input
  // meter peaks near, not over, 100%.
  GetParam(kInputGain)->InitDouble("Input gain", 0., 0., 24., 0.5, "dB");
  GetParam(kSource)->InitEnum("MRT3 hears", 0, {"This track", "Sidechain"});
  // MRT3 was trained with these guidance ranges and steps. The defaults are its recommended values.
  GetParam(kStyleGuidance)->InitDouble("Style guidance", 1.4, -1., 4., .2, "", IParam::kFlagStepped);
  GetParam(kAudioGuidance)->InitDouble("Audio guidance", .6, 0., 2., .1, "", IParam::kFlagStepped);
  GetParam(kRoleGuidance)->InitDouble("Role guidance", 3.6, -1., 4., .2, "", IParam::kFlagStepped);
  GetParam(kTemperature)->InitDouble("Temperature", 1., 0., 2., .05);
  GetParam(kTopK)->InitDouble("Top-k", 30., 1., 1024., 1., "", IParam::kFlagStepped, "", IParam::ShapePowCurve(3.));
#if defined(MRT_JAM_EMBEDDED)
  GetParam(kQuant)->InitEnum("Model", 0, {"Q4_K_M", "Q8_0"});
#if defined(__APPLE__)
  GetParam(kDevice)->InitEnum("Device", 0, {"Metal", "CPU"});
#else
  // Auto tries CUDA, then Vulkan.
  GetParam(kDevice)->InitEnum("Device", 0, {"Auto", "CUDA", "Vulkan", "CPU"});
#endif
  try {
    models_ = modelsDirectory(PLUG_NAME);
  } catch (const std::exception& error) {
    modelMessage_ = error.what();
  }
  refreshModels();
#endif

  mMakeGraphicsFunc = [this] { return MakeGraphics(*this, PLUG_WIDTH, PLUG_HEIGHT, PLUG_FPS, GetScaleForScreen(PLUG_WIDTH, PLUG_HEIGHT)); };
  mLayoutFunc = [this](IGraphics* g) {
    using namespace gary;
    g->LoadFont(font, ROBOTO_FN);
    g->AttachPanelBackground(Background());
    g->EnableMouseOver(true);
    g->AttachControl(new Text(IRECT(left, 14, right, 44), PLUG_NAME, Label(22.f, COLOR_WHITE)));
    // Presets: step back, the current preset (click for the menu), step on, save.
    g->AttachControl(at(IRECT(right - 290, 17, right - 262, 41), new Button([this](IControl*) { stepPreset(-1); }, "<", Button::Icon::none, 13.f)))
        ->SetTooltip("Previous preset");
    g->AttachControl(at(IRECT(right - 258, 17, right - 88, 41), new MenuButton(
        [this](IPopupMenu& menu) { fillPresetMenu(menu); }, [this](int item) { choosePresetMenuItem(item); }, 12.f)), kPresetName)
        ->SetTooltip("Choose a preset. A preset holds the style prompts, role and sound controls.");
    g->AttachControl(at(IRECT(right - 84, 17, right - 56, 41), new Button([this](IControl*) { stepPreset(1); }, ">", Button::Icon::none, 13.f)))
        ->SetTooltip("Next preset");
    g->AttachControl(at(IRECT(right - 52, 17, right, 41), new Button([this](IControl*) { savePreset(); }, "save", Button::Icon::none, 12.f)))
        ->SetTooltip("Save the style prompts, role and sound controls as a preset");
    g->AttachControl(new Text(IRECT(left, 46, right, 66), "", Label(13.f, COLOR_WHITE)), kStatus);
    g->AttachControl(new Text(IRECT(left, 66, right, 84), "", Label()), kMeter);
    g->AttachControl(new IPanelControl(IRECT(left, 91, right, 92), FrameSoft()));

#if defined(MRT_JAM_EMBEDDED)
    // Models and device. The first download takes a while, so the strip says
    // where it stands and the button cancels it.
    g->AttachControl(at(column(100, 146, 3, 0), new Choice(kDevice, "device")), kDeviceControl)
        ->SetTooltip(
#if defined(__APPLE__)
            "Metal runs on the GPU. CPU is far too slow to play live, but shows the app works.");
#else
            "Auto tries CUDA, then Vulkan. CPU is far too slow to play live, but shows the app works.");
#endif
    const IRECT modelArea(column(100, 146, 3, 1).L, 100, right, 146);
    g->AttachControl(new Text(IRECT(modelArea.L, 100, right, 116), "", Label(11.f, COLOR_WHITE)), kModelStatus)
        ->SetTooltip(("Models are stored in " + utf8(models_)).c_str());
    g->AttachControl(new ProgressBar(), kModelProgress)->SetTargetAndDrawRECTs(column(122, 146, 3, 1));
    g->AttachControl(at(column(118, 146, 3, 2), new Button([this](IControl*) {
      if (downloader_.busy()) downloader_.cancel();
      else if (missing_ > 0 && !models_.empty() && downloader_.start(models_, quant())) modelMessage_.clear();
    }, "download", Button::Icon::none, 13.f)), kDownload);
    g->AttachControl(new IPanelControl(IRECT(left, 153, right, 154), FrameSoft()));
#endif
    const float choiceTop = 102 + strip, choiceBottom = 148 + strip;
#if defined(MRT_JAM_EMBEDDED)
    g->AttachControl(at(column(choiceTop, choiceBottom, 4, 0), new Choice(kQuant, "model")), kQuantControl)
        ->SetTooltip("Q4_K_M is faster. Q8_0 is a little closer to the original and a larger download.");
#else
    if (localRuntime_.empty())
      g->AttachControl(at(column(choiceTop, choiceBottom, 4, 0), new Choice(kModel, "checkpoint")));
    else
      g->AttachControl(new Text(column(choiceTop + 18, choiceBottom, 4, 0), "mrt3 base", Label(12.f, COLOR_WHITE)));
#endif
    g->AttachControl(at(column(choiceTop, choiceBottom, 4, 1), new Choice(kGuitarInput, hostedPlugin ? "channels" : "guitar input")));
    g->AttachControl(at(column(choiceTop, choiceBottom, 4, 2), new Choice(kRole, "role")), kRoleControl)
        ->SetTooltip("The parts MRT3 plays. It is set when a session starts, so stop to change it.");
    g->AttachControl(at(column(choiceTop, choiceBottom, 4, 3), new Choice(kDelay, "extra delay")));

    // Levels, in the order hosts list them: what MRT3 hears, dry, input gain, accompaniment.
    const float levelTop = 160 + strip, levelBottom = 204 + strip;
    const int levels = hostedPlugin ? 4 : 3;
    int level = 0;
    if (hostedPlugin)
      g->AttachControl(at(column(levelTop, levelBottom, levels, level++), new Choice(kSource, "MRT3 hears")))
          ->SetTooltip("This track, or the track you pick as this plug-in's sidechain input");
    g->AttachControl(at(column(levelTop, levelBottom, levels, level++), new Slider(kDry, "dry")))
        ->SetTooltip(hostedPlugin ? "The level of this track passing through" : "Monitor level of your input. Leave it at zero when your interface monitors it.");
    g->AttachControl(at(column(levelTop, levelBottom, levels, level++), new Slider(kInputGain, "input gain")))
        ->SetTooltip("Raise a quiet source until the input meter peaks near 100%");
    g->AttachControl(at(column(levelTop, levelBottom, levels, level++), new Slider(kWet, "accompaniment")));

    g->AttachControl(at(column(216 + strip, 254 + strip, 2, 0), new Button([this](IControl*) {
      const auto state = stream_.phase();
      if (state == Phase::live || state == Phase::connecting || state == Phase::reconnecting) {
        recorder_.finish();
        stream_.stop();
      } else if (rateOkay_ && (loopbackPort_ || !localRuntime_.empty())) {
#if defined(MRT_JAM_EMBEDDED)
        if (missing_ > 0 || downloader_.busy()) return;
#endif
        publishStyles();
        StartOptions options;
        options.port = loopbackPort_;
        options.model = localRuntime_.empty() ? GetParam(kModel)->Int() : 0;
        options.role = GetParam(kRole)->Int();
        options.liveStyles = true;
        options.controls = soundControls();
        options.traceCsv = tracePath();
        options.localRuntime = localRuntime_;
#if defined(MRT_JAM_EMBEDDED)
        options.modelFile = transformerPath(models_, quant());
        options.codecFile = codecPath(models_);
        options.musiccocaDirectory = musiccocaPath(models_);
        options.backend = GetParam(kDevice)->GetDisplayText(GetParam(kDevice)->Int());
        std::transform(options.backend.begin(), options.backend.end(), options.backend.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
#endif
        if (stream_.start(options)) missed_ = 0;
      }
    }, "start", Button::Icon::none, 15.f)), kTransport);
    g->AttachControl(at(column(216 + strip, 254 + strip, 2, 1), new Button([this](IControl*) {
      if (recorder_.phase() == TakePhase::recording) recorder_.finish();
      else if (stream_.phase() == Phase::live) recorder_.start(takesDirectory());
    }, "record", Button::Icon::none, 15.f)), kRecord);

    g->AttachControl(new IPanelControl(IRECT(left, 265 + strip, right, 266 + strip), FrameSoft()));
    g->AttachControl(new Text(IRECT(left, 272 + strip, left + 60, 296 + strip), "sound", Label(16.f, COLOR_WHITE)));
    g->AttachControl(new Text(IRECT(left + 62, 272 + strip, right, 296 + strip), "changes apply while you play. double-click a slider to reset it.", Label()));
    struct SoundSlider { int param; const char* label; const char* tip; };
    static constexpr SoundSlider sound[]{
      {kStyleGuidance, "style guidance", "How firmly MRT3 follows the style prompts"},
      {kAudioGuidance, "audio guidance", "How closely MRT3 follows what it hears"},
      {kRoleGuidance, "role guidance", "How strictly MRT3 keeps to the chosen role"},
      {kTemperature, "temperature", "Lower is steadier and more repetitive. Higher is looser and stranger."},
      {kTopK, "top-k", "How many candidates MRT3 chooses from at each step"},
    };
    for (int i = 0; i < 5; ++i) {
      const auto bounds = i < 3 ? column(304 + strip, 348 + strip, 3, i) : column(356 + strip, 400 + strip, 3, i - 3);
      g->AttachControl(at(bounds, new Slider(sound[i].param, sound[i].label)), kSound + i)->SetTooltip(sound[i].tip);
    }
    g->AttachControl(at(column(356 + strip, 400 + strip, 3, 2).GetReducedFromTop(18), new Button([g](IControl*) {
      for (int i = 0; i < 5; ++i) g->GetControlWithTag(kSound + i)->SetValueToDefault();
    }, "defaults", Button::Icon::none, 13.f)))->SetTooltip("Return these to MRT3's recommended values");

    g->AttachControl(new IPanelControl(IRECT(left, stylesTop, right, stylesTop + 1), FrameSoft()));
    g->AttachControl(new Text(IRECT(left, stylesTop + 7, left + 130, stylesTop + 31), "style prompts", Label(16.f, COLOR_WHITE)));
    g->AttachControl(new Text(IRECT(left + 132, stylesTop + 7, right - 40, stylesTop + 31), "", Label()), kStyleHelp);
    g->AttachControl(at(IRECT(right - 30, stylesTop + 5, right, stylesTop + 33), new Button([this, g](IControl*) {
      const auto first = std::find(styleVisible_.begin(), styleVisible_.end(), false);
      if (first == styleVisible_.end()) return;
      // A new row starts silent, so whoever is playing the controls can roll
      // or type a prompt and then fade it in instead of hearing it jump in.
      const int row = static_cast<int>(first - styleVisible_.begin());
      g->GetControlWithTag(rowTag(row, kWeightSlider))->SetValueFromUserInput(0.);
      *first = true;
      updateStyleRows(*g);
      publishStyles();
    }, "+", Button::Icon::none, 18.f)), kAddStyle)->SetTooltip("Add a style prompt");

    for (int row = 0; row < maxStyles; ++row) {
      g->AttachControl(new PromptField(prompts_[row].text.c_str(), [this, row](const char* text) {
        prompts_[row].text = text;
        publishStyles();
      }), rowTag(row, kPromptField));
      g->AttachControl(new Slider(kStyleWeight + row, ""), rowTag(row, kWeightSlider))
          ->SetActionFunction([this](IControl*) { publishStyles(); })
          ->SetTooltip("Relative style weight. Zero mutes this prompt.");
      g->AttachControl(new Button([this, row](IControl*) { rollStyle(row); }, "", Button::Icon::dice), rowTag(row, kDice))
          ->SetTooltip("Roll a new style prompt");
      g->AttachControl(new Button([this, g, row](IControl*) {
        styleVisible_[row] = false;
        updateStyleRows(*g);
        publishStyles();
      }, "x", Button::Icon::none, 13.f), rowTag(row, kRemoveStyle))->SetTooltip("Remove this style from the mix");
    }
    g->AttachControl(new Text(IRECT(), !hostedPlugin ? "audio devices in File > Preferences. takes save to Music/" PLUG_NAME :
                                       embedded ? "MRT3 runs inside your DAW. takes save to Music/" PLUG_NAME :
                                       "needs a darius server, such as gary4local's. takes save to Music/" PLUG_NAME,
                              Label(11.f, TextFaint())), kFooter);
    g->EnableTooltips(true);
    updateStyleRows(*g);
  };
}

void MRTIPlug2Demo::updateStyleRows(IGraphics& g) {
  int visible = 0;
  for (int row = 0; row < maxStyles; ++row) {
    const float y = rowsTop + rowPitch * visible;
    const std::array<IRECT, kRowControls> bounds{{
      {left, y, right - 186, y + rowHeight}, {right - 176, y, right - 72, y + rowHeight},
      {right - 66, y, right - 36, y + rowHeight}, {right - 30, y, right, y + rowHeight}
    }};
    for (int control = 0; control < kRowControls; ++control) {
      auto* element = g.GetControlWithTag(rowTag(row, static_cast<RowControl>(control)));
      element->Hide(!styleVisible_[row]);
      if (styleVisible_[row]) element->SetTargetAndDrawRECTs(bounds[control]);
    }
    if (styleVisible_[row]) ++visible;
  }
  g.GetControlWithTag(kAddStyle)->SetDisabled(visible == maxStyles);
  static_cast<Text*>(g.GetControlWithTag(kStyleHelp))->SetStr(visible ?
      "relative weights. empty prompts are skipped." : "add a prompt to steer the accompaniment.");
  const float height = windowHeight(visible);
  g.GetControlWithTag(kFooter)->SetTargetAndDrawRECTs(IRECT(left, height - 26, right, height - 8));
  if (g.Height() != height) g.Resize(PLUG_WIDTH, static_cast<int>(height), g.GetDrawScale());
  g.GetControl(0)->SetTargetAndDrawRECTs(g.GetBounds());
  g.SetAllControlsDirty();
}

void MRTIPlug2Demo::publishStyles() {
  LivePrompts active;
  for (int row = 0; row < maxStyles; ++row) {
    publishedWeights_[row] = GetParam(kStyleWeight + row)->Int();
    if (styleVisible_[row]) active[row] = {prompts_[row].text, publishedWeights_[row]};
  }
  stream_.setStyles(active);
}

SoundControls MRTIPlug2Demo::soundControls() const {
  auto value = [this](int param) { return static_cast<float>(GetParam(param)->Value()); };
  return {value(kTemperature), static_cast<int>(std::lround(GetParam(kTopK)->Value())),
          value(kStyleGuidance), value(kAudioGuidance), value(kRoleGuidance)};
}

void MRTIPlug2Demo::rollStyle(int row) {
  struct Suggestion { int category; int roles; const char* text; };
  // The dice cycles through instrumentation, mood, and genre for each row.
  static constexpr Suggestion pool[]{
    {0, 1, "Bass guitar"}, {0, 1, "Upright bass"}, {0, 1, "Synth bass"},
    {0, 1, "Round electric bass with syncopated plucks"}, {0, 1, "Deep dub sub-bass"},
    {0, 1, "Warm upright jazz bass"}, {0, 1, "Rubbery analog synth bass"},
    {0, 2, "Congas"}, {0, 2, "Tambourine"}, {0, 2, "Brush kit"},
    {0, 2, "Roomy acoustic kit with ghost snares"}, {0, 2, "Brushed snare and soft ride cymbal"},
    {0, 2, "Punchy drum machine with tight hats"}, {0, 2, "Hand percussion and shakers"},
    {0, 4, "Saxophone"}, {0, 4, "Breathy tenor saxophone"}, {0, 4, "Alto saxophone solo"},
    {0, 4, "Trumpet"}, {0, 4, "Muted trumpet solo"}, {0, 4, "Trombone"},
    {0, 4, "Flute"}, {0, 4, "Clarinet"}, {0, 4, "Oboe"},
    {0, 4, "Violin"}, {0, 4, "Pizzicato cello"}, {0, 4, "Harp"},
    {0, 4, "Felt piano"}, {0, 4, "Hammond organ"}, {0, 4, "Vibraphone"},
    {0, 4, "Fingerpicked nylon-string guitar"}, {0, 4, "Slide guitar"}, {0, 4, "Analog synth lead"},
    {0, 4, "Warm Rhodes chords"}, {0, 4, "Airy flute counter-melody"},
    {0, 4, "Soft analog pads"}, {0, 4, "Muted brass stabs"},
    {1, 7, "Dreamy and spacious with a soft touch"}, {1, 7, "Dark, driving, and syncopated"},
    {1, 7, "Laid-back, dusty, and intimate"}, {1, 7, "Bright, playful, and bouncy"},
    {1, 7, "Loose and warm with a live-room feel"}, {1, 7, "Tense and sparse with lots of space"},
    {2, 7, "Liquid drum and bass"}, {2, 7, "Broken-beat neo-soul"}, {2, 7, "UK garage two-step"},
    {2, 7, "Dub reggae"}, {2, 7, "Disco funk"}, {2, 7, "Ambient jazz"}, {2, 7, "Downtempo trip-hop"}
  };
  static constexpr int roles[]{1, 2, 4, 3, 5, 6, 7};
  const auto category = diceCategory_[row];
  const int role = roles[GetParam(kRole)->Int()];
  std::vector<const char*> choices;
  for (const auto& suggestion : pool) {
    if (suggestion.category != category || !(suggestion.roles & role)) continue;
    if (std::none_of(prompts_.begin(), prompts_.end(), [&](const LivePrompt& prompt) { return prompt.text == suggestion.text; }))
      choices.push_back(suggestion.text);
  }
  diceCategory_[row] = (category + 1) % 3;
  if (choices.empty()) {
    for (const auto& suggestion : pool)
      if (suggestion.category == category && (suggestion.roles & role) && prompts_[row].text != suggestion.text)
        choices.push_back(suggestion.text);
  }
  if (choices.empty()) return;
  static std::mt19937 random(std::random_device{}());
  std::uniform_int_distribution<std::size_t> pick(0, choices.size() - 1);
  prompts_[row].text = choices[pick(random)];
  auto* field = static_cast<PromptField*>(GetUI()->GetControlWithTag(rowTag(row, kPromptField)));
  field->SetStr(prompts_[row].text.c_str());
  field->SetDirty(false);
  publishStyles();
}

Preset MRTIPlug2Demo::currentPreset() const {
  Preset preset;
  const auto* role = GetParam(kRole);
  preset.role = role->GetDisplayText(role->Value());
  for (int param = kStyleGuidance; param <= kTopK; ++param)
    preset.values[presetKey(GetParam(param)->GetName())] = GetParam(param)->Value();
  for (int row = 0; row < maxStyles; ++row)
    if (styleVisible_[row]) preset.styles.push_back({GetParam(kStyleWeight + row)->Int(), prompts_[row].text});
  return preset;
}

void MRTIPlug2Demo::setParameterFromUI(int param, double value) {
  const double normalized = GetParam(param)->ToNormalized(value);
  BeginInformHostOfParamChangeFromUI(param);
  SendParameterValueFromUI(param, normalized);
  EndInformHostOfParamChangeFromUI(param);
  if (auto* g = GetUI()) g->ForControlWithParam(param, [normalized](IControl* control) { control->SetValueFromDelegate(normalized); });
}

void MRTIPlug2Demo::applyPreset(const Preset& preset) {
  // The host hears each change, so it can record it and mark the set as changed.
  const auto* role = GetParam(kRole);
  for (int i = 0; i < role->NDisplayTexts(); ++i)
    if (presetKey(role->GetDisplayTextAtIdx(i)) == presetKey(preset.role)) setParameterFromUI(kRole, i);
  // A setting the preset leaves out returns to MRT3's recommended value.
  for (int param = kStyleGuidance; param <= kTopK; ++param) {
    const auto value = preset.values.find(presetKey(GetParam(param)->GetName()));
    setParameterFromUI(param, value == preset.values.end() ? GetParam(param)->GetDefault() : value->second);
  }
  for (int row = 0; row < maxStyles; ++row) {
    const bool shown = row < static_cast<int>(preset.styles.size());
    styleVisible_[row] = shown;
    prompts_[row].text = shown ? preset.styles[row].text : std::string{};
    if (shown) setParameterFromUI(kStyleWeight + row, preset.styles[row].weight);
  }
  if (auto* g = GetUI()) {
    for (int row = 0; row < maxStyles; ++row) {
      auto* field = static_cast<PromptField*>(g->GetControlWithTag(rowTag(row, kPromptField)));
      field->SetStr(prompts_[row].text.c_str());
      field->SetDirty(false);
    }
    updateStyleRows(*g);
  }
  publishStyles();
}

void MRTIPlug2Demo::loadPreset(const std::filesystem::path& path) {
  try {
    applyPreset(readPreset(path));
    presetName_ = utf8(path.stem());
    presetBaseline_ = formatPreset(currentPreset());
    presetNotice_.clear();
  } catch (const std::exception& error) {
    presetNotice_ = error.what();
  }
  updatePresetLabel();
}

void MRTIPlug2Demo::stepPreset(int direction) {
  std::vector<std::filesystem::path> presets;
  try {
    presets = listPresets(presetsDirectory());
  } catch (const std::exception& error) {
    presetNotice_ = error.what();
  }
  if (presets.empty()) {
    if (presetNotice_.empty()) presetNotice_ = "no presets saved yet";
    updatePresetLabel();
    return;
  }
  const auto count = static_cast<int>(presets.size());
  const auto current = std::find_if(presets.begin(), presets.end(), [this](const auto& path) { return utf8(path.stem()) == presetName_; });
  const int index = current == presets.end() ? (direction > 0 ? 0 : count - 1)
                                             : (static_cast<int>(current - presets.begin()) + direction + count) % count;
  loadPreset(presets[index]);
}

void MRTIPlug2Demo::fillPresetMenu(IPopupMenu& menu) {
  presetMenuFiles_.clear();
  try {
    presetMenuFiles_ = listPresets(presetsDirectory());
  } catch (const std::exception&) {
  }
  for (const auto& path : presetMenuFiles_) {
    const auto name = utf8(path.stem());
    menu.AddItem(name.c_str(), -1, name == presetName_ ? IPopupMenu::Item::kChecked : IPopupMenu::Item::kNoFlags);
  }
  if (presetMenuFiles_.empty()) menu.AddItem("no presets saved yet", -1, IPopupMenu::Item::kDisabled);
  menu.AddSeparator();
  menu.AddItem("save preset...");
  menu.AddItem("show presets folder");
}

void MRTIPlug2Demo::choosePresetMenuItem(int item) {
  const int files = static_cast<int>(presetMenuFiles_.size());
  const int actions = std::max(files, 1) + 1; // the files, or the empty note, then the separator
  if (item < files) loadPreset(presetMenuFiles_[item]);
  else if (item == actions) savePreset();
  else if (item == actions + 1) {
    try {
      const auto directory = presetsDirectory();
      std::filesystem::create_directories(directory);
      WDL_String path(utf8(directory).c_str());
      if (auto* g = GetUI()) g->RevealPathInExplorerOrFinder(path);
    } catch (const std::exception& error) {
      presetNotice_ = error.what();
    }
  }
}

void MRTIPlug2Demo::savePreset() {
  auto* g = GetUI();
  if (!g) return;
  std::filesystem::path directory;
  try {
    directory = presetsDirectory();
    std::filesystem::create_directories(directory);
  } catch (const std::exception& error) {
    presetNotice_ = error.what();
    return;
  }
  // The dialog asks before replacing a file. Its handler runs once it closes,
  // which is later on macOS.
  WDL_String fileName(presetName_.empty() ? "my preset" : presetName_.c_str());
  WDL_String path(utf8(directory).c_str());
  g->PromptForFile(fileName, path, EFileAction::Save, presetExtension, [this](const WDL_String& chosen, const WDL_String&) {
    if (!chosen.GetLength()) return;
    auto target = std::filesystem::u8path(chosen.Get());
    if (target.extension() != std::string(".") + presetExtension) target += std::string(".") + presetExtension;
    try {
      const auto preset = currentPreset();
      writePreset(target, preset);
      presetName_ = utf8(target.stem());
      presetBaseline_ = formatPreset(preset);
      presetNotice_.clear();
    } catch (const std::exception& error) {
      presetNotice_ = error.what();
    }
    updatePresetLabel();
  });
}

void MRTIPlug2Demo::updatePresetLabel() {
  auto* g = GetUI();
  if (!g) return;
  auto* button = static_cast<gary::MenuButton*>(g->GetControlWithTag(kPresetName));
  if (!button) return;
  std::string label;
  if (!presetNotice_.empty()) label = presetNotice_;
  else if (presetName_.empty()) label = "no preset";
  else label = presetName_ + (formatPreset(currentPreset()) == presetBaseline_ ? "" : " *");
  button->SetLabel(label.c_str());
}

void MRTIPlug2Demo::OnReset() {
  recorder_.finish();
  stream_.stop();
  rateOkay_ = std::abs(GetSampleRate() - sampleRate) < 1.;
}

std::filesystem::path MRTIPlug2Demo::runtimeDirectory() {
  // MRT_JAM_LOCAL_RUNTIME points either product at a runtime folder, such as
  // a build tree. The embedded app and plug-in otherwise use the runtime they
  // ship with: runtime\ beside the module on Windows (in a VST3, inside
  // Contents\x86_64-win), Contents/Resources/runtime in a macOS bundle. On
  // macOS the dylibs and Metal kernels share that folder, because GGML looks
  // for its kernels beside its own dylib; in a plug-in, the main bundle is
  // the host's.
  auto directory = localRuntimeDirectory();
  if (!directory.empty() || !embedded) return directory;
  try {
#if defined(__APPLE__)
    return moduleDirectory().parent_path() / "Resources" / "runtime";
#else
    return moduleDirectory() / "runtime";
#endif
  } catch (const std::exception&) {
    return {};
  }
}

#if defined(MRT_JAM_EMBEDDED)
Quant MRTIPlug2Demo::quant() const { return GetParam(kQuant)->Int() == 1 ? Quant::q8 : Quant::q4; }

void MRTIPlug2Demo::refreshModels() {
  checkedQuant_ = GetParam(kQuant)->Int();
  try {
    missing_ = models_.empty() ? 1 : missingBytes(models_, quant());
  } catch (const std::exception& error) {
    missing_ = 1;
    modelMessage_ = error.what();
  }
}
#endif

void MRTIPlug2Demo::OnIdle() {
  stream_.setControls(soundControls());
  updatePresetLabel();
  // Automation and MIDI-mapped knobs change the weights without touching the
  // sliders, so look for changes here as the sound controls do.
  for (int row = 0; row < maxStyles; ++row) {
    if (GetParam(kStyleWeight + row)->Int() != publishedWeights_[row]) {
      publishStyles();
      break;
    }
  }
#if defined(MRT_JAM_EMBEDDED)
  bool downloaded = false;
  std::string outcome;
  if (downloader_.takeResult(downloaded, outcome)) {
    modelMessage_ = downloaded ? std::string{} : outcome;
    refreshModels();
  }
  if (GetParam(kQuant)->Int() != checkedQuant_) refreshModels();
  const bool downloading = downloader_.busy();
  const bool needModels = missing_ > 0;
#else
  constexpr bool downloading = false, needModels = false;
#endif
  auto* g = GetUI();
  if (!g) return;
  const auto phase = stream_.phase();
  const bool local = !localRuntime_.empty();
  const bool invalidPort = !local && !loopbackPort_;
  const bool idle = phase == Phase::stopped || phase == Phase::failed;
  std::string status = local ? "local MRT3" : "darius server at " + endpoint_;
  if (embedded && needModels) status = downloading ? "downloading the models..." : "download the models to start";
  if (embedded && !needModels) status = "ready to play on this computer";
  const char* button = "start";
  if (!rateOkay_) status = hostedPlugin ? "set the host's sample rate to 48 kHz" : "select 48 kHz in File > Preferences";
  if (offline_) status = "paused while the host renders offline";
  if (phase == Phase::connecting) { status = local ? "warming up local MRT3..." : "connecting to " + endpoint_ + "..."; button = "cancel"; }
  if (phase == Phase::live) {
    const auto device = stream_.device();
    status = local ? "live on this computer" + (device.empty() ? std::string{} : " (" + device + ")") : "live at " + endpoint_;
    button = "stop";
  }
  if (phase == Phase::reconnecting) { status = "reconnecting to " + endpoint_ + "..."; button = "stop"; }
  if (phase == Phase::closing) status = local ? "stopping..." : "disconnecting...";
  if (invalidPort) status = "set MRT_JAM_PORT to 1-65535 and relaunch";
  const auto take = recorder_.phase();
  const bool showError = phase == Phase::failed || (local && phase == Phase::live);
  const auto error = take == TakePhase::failed ? recorder_.error() :
                     showError ? stream_.message() : std::string{};
  auto* statusText = static_cast<Text*>(g->GetControlWithTag(kStatus));
  statusText->SetStr(error.empty() ? status.c_str() : error.c_str());
  IColor statusColor = !error.empty() ? gary::Red() : phase == Phase::live ? gary::Green() : COLOR_WHITE;
  if (statusColor != statusText->GetText().mFGColor) {
    statusText->SetText(statusText->GetText().WithFGColor(statusColor));
    statusText->SetDirty(false);
  }
  char meters[112];
  std::snprintf(meters, sizeof(meters), "input %.0f%%     %s %.1f ms     missed output blocks %d",
                inputPeak_.load() * 100, local ? "local tick" : "rtt", stream_.blockTimeTenths() / 10., missed_.load());
  static_cast<Text*>(g->GetControlWithTag(kMeter))->SetStr(meters);
  auto* transport = static_cast<gary::Button*>(g->GetControlWithTag(kTransport));
  transport->SetLabel(button);
  transport->SetActive(phase == Phase::live || phase == Phase::reconnecting);
  transport->SetDisabled(invalidPort || !rateOkay_ || phase == Phase::closing || (idle && (needModels || downloading)));
  g->GetControlWithTag(kRoleControl)->SetDisabled(!idle);
#if defined(MRT_JAM_EMBEDDED)
  std::string modelStatus = downloader_.status();
  bool modelError = false;
  if (!downloading) {
    modelError = !modelMessage_.empty();
    modelStatus = modelError ? modelMessage_ :
                  needModels ? quantName(quant()) + " needs " + humanBytes(missing_) + " from Hugging Face" :
                  quantName(quant()) + " models ready";
  }
  auto* modelText = static_cast<Text*>(g->GetControlWithTag(kModelStatus));
  modelText->SetStr(modelStatus.c_str());
  IColor modelColor = modelError ? gary::Red() : needModels ? COLOR_WHITE : gary::Green();
  if (modelColor != modelText->GetText().mFGColor) {
    modelText->SetText(modelText->GetText().WithFGColor(modelColor));
    modelText->SetDirty(false);
  }
  static_cast<ProgressBar*>(g->GetControlWithTag(kModelProgress))
      ->SetProgress(downloading ? downloader_.progress() : needModels ? 0.f : 1.f);
  auto* download = static_cast<gary::Button*>(g->GetControlWithTag(kDownload));
  const auto downloadLabel = downloading ? std::string("cancel") : needModels ? "download " + humanBytes(missing_) : std::string("downloaded");
  download->SetLabel(downloadLabel.c_str());
  download->SetActive(downloading);
  download->SetDisabled(!downloading && (!needModels || !idle || models_.empty()));
  g->GetControlWithTag(kQuantControl)->SetDisabled(!idle || downloading);
  g->GetControlWithTag(kDeviceControl)->SetDisabled(!idle);
#endif
  const char* recordLabel = "record";
  if (take == TakePhase::recording) recordLabel = "finish take";
  if (take == TakePhase::saving) recordLabel = "saving take...";
  auto* record = static_cast<gary::Button*>(g->GetControlWithTag(kRecord));
  record->SetLabel(recordLabel);
  record->SetActive(take == TakePhase::recording);
  record->SetDisabled(take == TakePhase::saving || (take != TakePhase::recording && phase != Phase::live));
}

void MRTIPlug2Demo::ProcessBlock(sample** inputs, sample** outputs, int frames) {
  // A bounce or freeze runs faster than real time, which no live stream can
  // follow. Pass the track through until playback is real time again.
  offline_ = GetRenderingOffline();
  if (offline_) {
    for (int channel = 0; channel < 2; ++channel)
      std::copy_n(inputs[channel], frames, outputs[channel]);
    return;
  }
  const auto epoch = stream_.epoch();
  Block received;
  while (stream_.popPlayback(received)) {
    if (epoch && received.epoch == epoch)
      future_[received.sequence % slots] = received;
  }
  const int channels = GetParam(kGuitarInput)->Int();
  const auto gain = DBToAmp(GetParam(kInputGain)->Value());
  sample** source = hostedPlugin && GetParam(kSource)->Int() == 1 ? inputs + 2 : inputs;
  const auto dry = GetParam(kDry)->Value() / 100.;
  const auto wet = GetParam(kWet)->Value() / 100.;
  const unsigned delay = GetParam(kDelay)->Int();
  const auto lead = stream_.lead();
  float peak = inputPeak_.load() * 0.97f;
  for (int i = 0; i < frames; ++i) {
    sample left = gain * source[0][i];
    sample right = gain * source[1][i];
    if (channels == 0) right = left;
    if (channels == 1) left = right;
    peak = std::max(peak, static_cast<float>(std::max(std::abs(left), std::abs(right))));
    if (offset_ == 0) {
      if (epoch != epoch_) {
        epoch_ = epoch;
        sequence_ = 0;
      }
      recordingBlock_ = recorder_.phase() == TakePhase::recording;
      playing_ = nullptr;
      if (epoch_ && sequence_ >= delay) {
        const auto target = sequence_ - delay;
        const auto& candidate = future_[target % slots];
        if (candidate.epoch == epoch && candidate.sequence == target) playing_ = &candidate;
        else if (target >= lead) ++missed_;
      }
    }
    const int at = 2 * offset_;
    const double wetLeft = playing_ ? playing_->pcm[at] / 32768. : 0.;
    const double wetRight = playing_ ? playing_->pcm[at + 1] / 32768. : 0.;
    if (hostedPlugin) {
      outputs[0][i] = dry * inputs[0][i] + wet * wetLeft;
      outputs[1][i] = dry * inputs[1][i] + wet * wetRight;
    } else {
      outputs[0][i] = std::clamp(dry * left + wet * wetLeft, -1., 1.);
      outputs[1][i] = std::clamp(dry * right + wet * wetRight, -1., 1.);
    }
    if (epoch_ || recordingBlock_) {
      captured_.pcm[at] = static_cast<int16_t>(32767. * std::clamp<double>(left, -1., 1.));
      captured_.pcm[at + 1] = static_cast<int16_t>(32767. * std::clamp<double>(right, -1., 1.));
    }
    if (++offset_ == framesPerPacket) {
      if (recordingBlock_) {
        // Match the guitar's timeline and give accompaniment the duration of this block to arrive.
        const auto& aligned = future_[sequence_ % slots];
        const bool matched = epoch_ && aligned.epoch == epoch_ && aligned.sequence == sequence_;
        recorder_.append(captured_.pcm, matched ? &aligned.pcm : nullptr);
      }
      if (epoch_ && epoch_ == epoch) {
        captured_.epoch = epoch_;
        captured_.sequence = sequence_++;
        stream_.pushCapture(captured_);
      }
      offset_ = 0;
    }
  }
  inputPeak_ = peak;
}

bool MRTIPlug2Demo::SerializeState(IByteChunk& chunk) const {
  chunk.Put(&stateVersion);
  for (int row = 0; row < maxStyles; ++row) {
    const int visible = styleVisible_[row];
    chunk.Put(&visible);
    chunk.PutStr(prompts_[row].text.c_str());
  }
  chunk.PutStr(presetName_.c_str());
  chunk.PutStr(presetBaseline_.c_str());
  return SerializeParams(chunk);
}

int MRTIPlug2Demo::UnserializeState(const IByteChunk& chunk, int startPos) {
  int version = 0;
  int position = chunk.Get(&version, startPos);
  if (position < 0 || version < 1 || version > stateVersion) return unserializeOldParams(chunk, startPos);
  for (int row = 0; row < maxStyles && position >= 0; ++row) {
    int visible = 0;
    WDL_String text;
    position = chunk.Get(&visible, position);
    if (position >= 0) position = chunk.GetStr(text, position);
    if (position < 0) break;
    styleVisible_[row] = visible != 0;
    prompts_[row].text = text.Get();
  }
  presetName_.clear();
  presetBaseline_.clear();
  if (version >= 2 && position >= 0) {
    WDL_String name, baseline;
    position = chunk.GetStr(name, position);
    if (position >= 0) position = chunk.GetStr(baseline, position);
    if (position >= 0) {
      presetName_ = name.Get();
      presetBaseline_ = baseline.Get();
    }
  }
  presetNotice_.clear();
  if (position < 0) return position;
  return version < 3 ? unserializeOldParams(chunk, position) : UnserializeParams(chunk, position);
}

// Before state version 3 the parameters were saved in the order of this list.
int MRTIPlug2Demo::unserializeOldParams(const IByteChunk& chunk, int startPos) {
  static constexpr int oldOrder[] {
    kModel, kGuitarInput, kDelay, kDry, kWet, kRole, kStyleWeight, kStyleWeight + 1, kStyleWeight + 2, kStyleWeight + 3,
    kInputGain, kSource, kStyleGuidance, kAudioGuidance, kRoleGuidance, kTemperature, kTopK,
#if defined(MRT_JAM_EMBEDDED)
    kQuant, kDevice,
#endif
  };
  static_assert(sizeof(oldOrder) / sizeof(oldOrder[0]) == kParams, "every parameter has an old position");
  int position = startPos;
  ENTER_PARAMS_MUTEX
  for (const int param : oldOrder) {
    double value = 0.;
    position = chunk.Get(&value, position);
    if (position < 0) break;
    GetParam(param)->Set(value);
  }
  // The plug-in used to pass its track through at full level whatever dry said.
  if (hostedPlugin) GetParam(kDry)->Set(100.);
  OnParamReset(kPresetRecall);
  LEAVE_PARAMS_MUTEX
  return position;
}

void MRTIPlug2Demo::OnRestoreState() {
  Plugin::OnRestoreState();
  if (auto* g = GetUI()) {
    for (int row = 0; row < maxStyles; ++row) {
      auto* field = static_cast<PromptField*>(g->GetControlWithTag(rowTag(row, kPromptField)));
      field->SetStr(prompts_[row].text.c_str());
      field->SetDirty(false);
    }
    updateStyleRows(*g);
  }
  publishStyles();
}

#if defined(VST3_API)
void MRTIPlug2Demo::GetBusName(ERoute direction, int busIdx, int, WDL_String& name) const {
  if (direction == ERoute::kOutput) name.Set("Output");
  else name.Set(busIdx ? "Sidechain" : "Input");
}
#endif
