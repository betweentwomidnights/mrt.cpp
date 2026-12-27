#include "MRT2Keys.h"
#include "IPlug_include_in_plug_src.h"
#include "IControls.h"
#include "JamControls.h"
#include "Platform.h"

#include <algorithm>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <random>

using namespace iplug;
using namespace igraphics;
using namespace mrtjam;
using ui::PromptField;

namespace {
enum Tags { kStatus = 1, kMeter, kPresetName, kModelStatus, kDownload, kModelsFolder, kModelControl, kDeviceControl, kTempoControl,
            kTransport, kRecord, kForget, kCountIn, kClip, kAddStyle, kStyleHelp, kFooter, kKeyboard, kSound,
            kRows = kSound + (kTopK - kStyleGuidance + 1) };
enum RowControl { kPromptField, kWeightSlider, kDice, kRemoveStyle, kRowControls };
using Text = ITextControl;
#if defined(VST3_API)
constexpr bool hostedPlugin = true;
#else
constexpr bool hostedPlugin = false;
#endif
constexpr int stateVersion = 1;

constexpr const char* modelNames[]{"Base Q8_0", "Base Q4_K_M", "Small Q8_0"}; // in the order of Mrt2

// The choices a preset saves, besides the sound sliders.
constexpr int presetChoices[]{kNotes, kAttack, kDrums, kPulse};
constexpr double pulseBeats[]{0, 4, 2, 1, .5};

// Layout, in points. The window grows by one row pitch for each style prompt.
constexpr float left = 24, right = PLUG_WIDTH - 24, gutter = 12;
constexpr float rowsTop = 561, rowPitch = 42, rowHeight = 32, keysHeight = 90;

int rowTag(int row, RowControl control) { return kRows + row * kRowControls + control; }

IRECT column(float top, float bottom, int count, int index) {
  const float width = (right - left - gutter * (count - 1)) / count;
  const float x = left + index * (width + gutter);
  return IRECT(x, top, x + width, bottom);
}

template <class Control> Control* at(const IRECT& bounds, Control* control) {
  control->SetTargetAndDrawRECTs(bounds);
  return control;
}

float keysTop(int visibleRows) { return rowsTop + rowPitch * visibleRows + 8; }
float windowHeight(int visibleRows) { return keysTop(visibleRows) + keysHeight + 36; }

std::string lower(std::string text) {
  std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return text;
}

std::filesystem::path modelsPointer() { return applicationDataDirectory(PLUG_NAME) / "models-folder.txt"; }
std::filesystem::path presetsFolder() { return documentsDirectory() / PLUG_NAME / "Presets"; }

std::filesystem::path runtimeDirectory() {
  // MRT_JAM_LOCAL_RUNTIME points at a runtime folder, such as a build tree.
  // Otherwise it is runtime beside the module, or in a macOS bundle's Resources.
  const auto directory = localRuntimeDirectory();
  if (!directory.empty()) return directory;
#if defined(__APPLE__)
  return moduleDirectory().parent_path() / "Resources" / "runtime";
#else
  return moduleDirectory() / "runtime";
#endif
}

void setText(IGraphics& g, int tag, const std::string& text, IColor color) {
  auto* control = static_cast<Text*>(g.GetControlWithTag(tag));
  control->SetStr(text.c_str());
  if (color != control->GetText().mFGColor) {
    control->SetText(control->GetText().WithFGColor(color));
    control->SetDirty(false);
  }
}
}

MRT2Keys::MRT2Keys(const InstanceInfo& info) : Plugin(info, MakeConfig(kParams, 1)) {
  GetParam(kNotes)->InitEnum("Notes", 0, {"My notes only", "MRT2 joins in"});
  GetParam(kAttack)->InitEnum("Attack", 0, {"As I play", "MRT2 phrases"});
  GetParam(kDrums)->InitEnum("Drums", 0, {"Off", "On", "Auto"});
  GetParam(kPulse)->InitEnum("Pulse", 0, {"Off", "Every bar", "Half notes", "Every beat", "Eighth notes"});
  GetParam(kTempo)->InitDouble("Tempo", 110., 60., 200., 1., "bpm");
  // The ranges and steps MRT2 was trained with. Its own note guidance is 1,
  // which leaves out some of the notes played.
  GetParam(kStyleGuidance)->InitDouble("Style guidance", 3., -1., 7., .2, "", IParam::kFlagStepped);
  GetParam(kNoteGuidance)->InitDouble("Note guidance", 5., -1., 7., .2, "", IParam::kFlagStepped);
  GetParam(kDrumGuidance)->InitDouble("Drum guidance", 1., -1., 7., 1., "", IParam::kFlagStepped);
  GetParam(kTemperature)->InitDouble("Temperature", 1.3, 0., 2., .05);
  GetParam(kTopK)->InitDouble("Top-k", 40., 1., 1024., 1., "", IParam::kFlagStepped, "", IParam::ShapePowCurve(3.));
  GetParam(kVolume)->InitDouble("Volume", 0., -40., 12., .5, "dB");
  GetParam(kBuffer)->InitDouble("Buffer", 40., 24., 120., 1., "ms", IParam::kFlagStepped);
  for (int i = 0; i < maxStyles; ++i)
    GetParam(kStyleWeight + i)->InitInt(("Style weight " + std::to_string(i + 1)).c_str(), 100, 0, 100, "%");
  GetParam(kModel)->InitEnum("Model", 0, {modelNames[0], modelNames[1], modelNames[2]});
#if defined(__APPLE__)
  GetParam(kDevice)->InitEnum("Device", 0, {"Metal", "CPU"});
#else
  GetParam(kDevice)->InitEnum("Device", 0, {"Auto", "CUDA", "Vulkan", "CPU"});
#endif
  prompts_[0].text = "Rhodes electric piano playing long sustained chords";
  findModels();
  publishedControls_ = controls();
  engine_.setControls(publishedControls_);
  publishStyles();

  mMakeGraphicsFunc = [this] { return MakeGraphics(*this, PLUG_WIDTH, PLUG_HEIGHT, PLUG_FPS, GetScaleForScreen(PLUG_WIDTH, PLUG_HEIGHT)); };
  mLayoutFunc = [this](IGraphics* g) { layout(*g); };
}

void MRT2Keys::layout(IGraphics& graphics) {
  using namespace ui;
  auto* g = &graphics;
  g->LoadFont(font, ROBOTO_FN);
  g->AttachPanelBackground(Background());
  g->EnableMouseOver(true);
  g->AttachControl(new Text(IRECT(left, 16, right, 50), PLUG_NAME, Label(22.f, COLOR_WHITE)));
  g->AttachControl(at(IRECT(right - 260, 19, right - 66, 45), new MenuButton(
      [this](IPopupMenu& menu) { fillPresetMenu(menu); }, [this](int item) { choosePresetMenuItem(item); }, 12.f)), kPresetName)
      ->SetTooltip("Choose a preset. A preset holds the style prompts, note settings and sound controls.");
  g->AttachControl(at(IRECT(right - 60, 19, right, 45), new Button([this](IControl*) { savePreset(); }, "save", Button::Icon::none, 12.f)))
      ->SetTooltip("Save the style prompts, note settings and sound controls as a preset");
  g->AttachControl(new Text(IRECT(left, 52, right, 74), "", Label(13.f, COLOR_WHITE)), kStatus);
  g->AttachControl(new Text(IRECT(left, 75, right, 95), "", Label()), kMeter);
  g->AttachControl(new IPanelControl(IRECT(left, 103, right, 104), FrameSoft()));

  // Model, device and where the files are.
  g->AttachControl(at(column(112, 162, 4, 0), new Choice(kModel, "model")), kModelControl)
      ->SetTooltip("Base sounds best, and Q4_K_M is the smaller download of it. Small is lighter on the GPU. Stop to change it.");
  g->AttachControl(at(column(112, 162, 4, 1), new Choice(kDevice, "device")), kDeviceControl)
#if defined(__APPLE__)
      ->SetTooltip("Metal runs on the GPU. CPU is too slow to play live.");
#else
      ->SetTooltip("Auto tries CUDA, then Vulkan. CPU is too slow to play live.");
#endif
  g->AttachControl(new Text(IRECT(column(112, 162, 4, 2).L, 112, right, 112 + labelHeight), "", Label(11.f, COLOR_WHITE)), kModelStatus);
  g->AttachControl(at(column(112 + labelPitch, 162, 4, 2), new Button([this](IControl*) {
    if (downloader_.busy()) downloader_.cancel();
    else if (!missing_.empty() && downloader_.start(models_, missing_)) modelError_.clear();
  }, "download", Button::Icon::none, 13.f)), kDownload)->SetTooltip("Download the missing files from Hugging Face into the models folder");
  g->AttachControl(at(column(112 + labelPitch, 162, 4, 3), new Button([this](IControl*) { chooseModels(); }, "folder...", Button::Icon::none, 13.f)), kModelsFolder)
      ->SetTooltip("Use another models folder, such as models/darius in gary4local's storage folder");
  g->AttachControl(new IPanelControl(IRECT(left, 171, right, 172), FrameSoft()));

  // How MRT2 treats the keys.
  g->AttachControl(at(column(180, 230, 3, 0), new Choice(kNotes, "notes")))
      ->SetTooltip("Play only the keys you hold, or let MRT2 add its own notes around them");
  g->AttachControl(at(column(180, 230, 3, 1), new Choice(kAttack, "attack")))
      ->SetTooltip("Strike each note when you play it, or let MRT2 choose how the held notes are played");
  g->AttachControl(at(column(180, 230, 3, 2), new Choice(kDrums, "drums")));
  g->AttachControl(at(column(239, 289, 3, 0), new Choice(kPulse, "pulse")))
      ->SetTooltip("Strike held notes again on the beat. MRT2 follows the tempo best with notes on every beat.");
  if (hostedPlugin)
    g->AttachControl(new Text(column(239, 289, 3, 1), "", Label(13.f, COLOR_WHITE)), kTempoControl);
  else
    g->AttachControl(at(column(239, 289, 3, 1), new Slider(kTempo, "tempo")), kTempoControl)
        ->SetTooltip("The tempo of the pulse and the count-in");
  // What MRT2 remembers, about the last 20 seconds.
  const IRECT memory = column(239, 289, 3, 2);
  g->AttachControl(new Text(memory.GetFromTop(labelHeight), "memory", Label()));
  const IRECT buttons = memory.GetReducedFromTop(labelPitch);
  auto third = [&](int i) { return IRECT(buttons.L + i * (buttons.W() + 6) / 3, buttons.T, buttons.L + (i + 1) * (buttons.W() + 6) / 3 - 6, buttons.B); };
  g->AttachControl(at(third(0), new Button([this](IControl*) {
    notice_.clear();
    engine_.note({NoteEvent::allOff});
    engine_.restart();
  }, "forget", Button::Icon::none, 11.f)), kForget)->SetTooltip("Start afresh. MRT2 otherwise keeps the feel of the last 20 seconds.");
  g->AttachControl(at(third(1), new Button([this](IControl*) {
    notice_.clear();
    engine_.restartWithCountIn(tempo());
  }, "count-in", Button::Icon::none, 11.f)), kCountIn)->SetTooltip("Start afresh with four silent bars of drums at the tempo in mind, and come in on the beat");
  g->AttachControl(at(third(2), new Button([this](IControl*) { continueFromClip(); }, "clip...", Button::Icon::none, 11.f)), kClip)
      ->SetTooltip("Continue from the last 20 seconds of a WAV file");

  g->AttachControl(at(column(302, 343, 2, 0), new Button([this](IControl*) { toggleTransport(); }, "start", Button::Icon::none, 15.f)), kTransport);
  g->AttachControl(at(column(302, 343, 2, 1), new Button([this](IControl*) {
    if (recorder_.phase() == TakePhase::recording) recorder_.finish();
    else if (engine_.phase() == Phase::live) {
      try {
        recorder_.start(musicDirectory() / PLUG_NAME);
      } catch (const std::exception& error) {
        notice_ = error.what();
      }
    }
  }, "record", Button::Icon::none, 15.f)), kRecord);
  g->AttachControl(new IPanelControl(IRECT(left, 355, right, 356), FrameSoft()));

  g->AttachControl(new Text(IRECT(left, 363, left + 72, 389), "sound", Label(16.f, COLOR_WHITE)));
  g->AttachControl(new Text(IRECT(left + 74, 363, right, 389), "changes apply while you play. double-click a slider to reset it.", Label()));
  struct SoundSlider { int param; const char* label; const char* tip; };
  static constexpr SoundSlider sound[]{
    {kStyleGuidance, "style guidance", "How firmly MRT2 follows the style prompts"},
    {kNoteGuidance, "note guidance", "How firmly MRT2 follows your keys. Low values miss notes."},
    {kDrumGuidance, "drum guidance", "How firmly MRT2 follows the drums setting"},
    {kTemperature, "temperature", "Lower is steadier and more repetitive. Higher is looser and stranger."},
    {kTopK, "top-k", "How many candidates MRT2 chooses from at each step"},
    {kVolume, "volume", "Output level. Takes are recorded before it."},
    {kBuffer, "buffer", "Audio kept ready. Lower answers your keys sooner. Raise it if blocks are missed."},
  };
  for (int i = 0; i < 7; ++i) {
    const auto bounds = i < 4 ? column(393, 441, 4, i) : column(449, 497, 4, i - 4);
    g->AttachControl(at(bounds, new Slider(sound[i].param, sound[i].label)), i < 5 ? kSound + i : kNoTag)->SetTooltip(sound[i].tip);
  }
  g->AttachControl(at(column(449, 497, 4, 3).GetReducedFromTop(labelPitch), new Button([g](IControl*) {
    for (int i = 0; i < 5; ++i) g->GetControlWithTag(kSound + i)->SetValueToDefault();
  }, "defaults", Button::Icon::none, 13.f)))->SetTooltip("Reset the guidance, temperature and top-k");

  const float stylesTop = rowsTop - 41;
  g->AttachControl(new IPanelControl(IRECT(left, stylesTop - 9, right, stylesTop - 8), FrameSoft()));
  g->AttachControl(new Text(IRECT(left, stylesTop + 2, left + 154, stylesTop + 28), "style prompts", Label(16.f, COLOR_WHITE)));
  g->AttachControl(new Text(IRECT(left + 156, stylesTop + 2, right - 42, stylesTop + 28), "", Label()), kStyleHelp);
  g->AttachControl(at(IRECT(right - 32, stylesTop, right, stylesTop + 30), new Button([this, g](IControl*) {
    const auto first = std::find(styleVisible_.begin(), styleVisible_.end(), false);
    if (first == styleVisible_.end()) return;
    // A new row starts silent, so its prompt can be typed and then faded in.
    g->GetControlWithTag(rowTag(static_cast<int>(first - styleVisible_.begin()), kWeightSlider))->SetValueFromUserInput(0.);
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

  const IRECT keys(left, keysTop(maxStyles), right, keysTop(maxStyles) + keysHeight);
  g->AttachControl(new IVKeyboardControl(keys, 36, 96, false, IColor(255, 225, 225, 225), COLOR_BLACK, Red(), Frame(), Red()), kKeyboard);
  g->AttachControl(new Text(IRECT(), hostedPlugin ? "play it from a MIDI track. takes save to Music/" PLUG_NAME :
      "audio and MIDI devices in File > Preferences. the computer keys A to K play too, Z and X shift the octave.",
      Label(11.f, TextFaint())), kFooter);
  if (!hostedPlugin) {
    // A host has its own uses for the computer keyboard.
    g->SetQwertyMidiKeyHandlerFunc([g](const IMidiMsg& msg) {
      g->GetControlWithTag(kKeyboard)->As<IVKeyboardControl>()->SetNoteFromMidi(msg.NoteNumber(), msg.StatusMsg() == IMidiMsg::kNoteOn);
    });
  }
  g->EnableTooltips(true);
  updateStyleRows(*g);
}

void MRT2Keys::updateStyleRows(IGraphics& g) {
  int visible = 0;
  for (int row = 0; row < maxStyles; ++row) {
    const float y = rowsTop + rowPitch * visible;
    const std::array<IRECT, kRowControls> bounds{{
      {left, y, right - 212, y + rowHeight}, {right - 202, y, right - 76, y + rowHeight},
      {right - 70, y, right - 38, y + rowHeight}, {right - 32, y, right, y + rowHeight}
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
      "relative weights. empty prompts are skipped." : "add a prompt to choose the sound.");
  const float height = windowHeight(visible);
  g.GetControlWithTag(kKeyboard)->SetRECT(IRECT(left, keysTop(visible), right, keysTop(visible) + keysHeight));
  g.GetControlWithTag(kKeyboard)->OnResize();
  g.GetControlWithTag(kFooter)->SetTargetAndDrawRECTs(IRECT(left, height - 28, right, height - 8));
  if (g.Height() != height) g.Resize(PLUG_WIDTH, static_cast<int>(height), g.GetDrawScale());
  g.GetControl(0)->SetTargetAndDrawRECTs(g.GetBounds());
  g.SetAllControlsDirty();
}

void MRT2Keys::publishStyles() {
  LivePrompts active;
  for (int row = 0; row < maxStyles; ++row) {
    publishedWeights_[row] = GetParam(kStyleWeight + row)->Int();
    if (styleVisible_[row]) active[row] = {prompts_[row].text, publishedWeights_[row]};
  }
  engine_.setStyles(active);
}

void MRT2Keys::rollStyle(int row) {
  // The dice cycles through instruments, moods and genres for each row.
  static const std::vector<const char*> pool[]{
    {"Warm Rhodes electric piano", "Felt piano", "Grand piano in a large hall", "Hammond organ with a Leslie", "Clavinet with wah",
     "Vibraphone", "Marimba", "Celesta", "Harpsichord", "Analog polysynth", "Soft analog pads", "Detuned supersaw", "FM bells",
     "Fingerpicked nylon-string guitar", "Clean electric guitar with chorus", "Overdriven electric guitar", "Harp",
     "String quartet", "Lush string section", "Muted brass stabs", "Saxophone section", "Wordless choir", "Accordion", "Kalimba"},
    {"Dreamy and spacious with a soft touch", "Dark, driving, and syncopated", "Laid-back, dusty, and intimate",
     "Bright, playful, and bouncy", "Loose and warm with a live-room feel", "Tense and sparse with lots of space",
     "Lo-fi cassette with wow and flutter", "Huge and cinematic"},
    {"Broken-beat neo-soul", "UK garage two-step", "Dub reggae", "Disco funk", "Ambient jazz", "Downtempo trip-hop",
     "Deep house", "Liquid drum and bass", "Synthwave", "Bossa nova", "Gospel", "Shoegaze"},
  };
  const auto category = diceCategory_[row];
  diceCategory_[row] = (category + 1) % 3;
  std::vector<const char*> choices;
  std::copy_if(pool[category].begin(), pool[category].end(), std::back_inserter(choices), [&](const char* text) {
    return std::none_of(prompts_.begin(), prompts_.end(), [&](const LivePrompt& prompt) { return prompt.text == text; });
  });
  static std::mt19937 random(std::random_device{}());
  prompts_[row].text = choices[std::uniform_int_distribution<size_t>(0, choices.size() - 1)(random)];
  auto* field = static_cast<PromptField*>(GetUI()->GetControlWithTag(rowTag(row, kPromptField)));
  field->SetStr(prompts_[row].text.c_str());
  field->SetDirty(false);
  publishStyles();
}

KeysControls MRT2Keys::controls() const {
  auto value = [this](int param) { return static_cast<float>(GetParam(param)->Value()); };
  KeysControls next;
  next.temperature = value(kTemperature);
  next.topK = static_cast<int>(std::lround(GetParam(kTopK)->Value()));
  next.styleGuidance = value(kStyleGuidance);
  next.noteGuidance = value(kNoteGuidance);
  next.drumGuidance = value(kDrumGuidance);
  static constexpr int drums[]{MRT_DRUMS_OFF, MRT_DRUMS_ON, MRT_DRUMS_AUTO};
  next.drums = drums[GetParam(kDrums)->Int()];
  next.onlyMyNotes = GetParam(kNotes)->Int() == 0;
  next.strike = GetParam(kAttack)->Int() == 0;
  next.pulseBeats = pulseBeats[GetParam(kPulse)->Int()];
  next.bufferFrames = static_cast<int>(GetParam(kBuffer)->Value() * sampleRate / 1000);
  return next;
}

double MRT2Keys::tempo() const { return hostedPlugin ? std::clamp(hostTempo_.load(), 30., 300.) : GetParam(kTempo)->Value(); }

void MRT2Keys::toggleTransport() {
  notice_.clear();
  const auto phase = engine_.phase();
  if (phase == Phase::live || phase == Phase::connecting) {
    recorder_.finish();
    engine_.stop();
    return;
  }
  if (!rateOkay_ || !missing_.empty() || downloader_.busy()) return;
  try {
    KeysOptions options;
    options.runtime = runtimeDirectory();
    const auto model = modelFiles(static_cast<Mrt2>(GetParam(kModel)->Int())).back();
    options.models = {models_ / std::filesystem::u8path(model.localPath), codecPath(models_), musiccocaPath(models_)};
    options.backend = lower(GetParam(kDevice)->GetDisplayText(GetParam(kDevice)->Int()));
    options.seed = std::random_device{}();
    engine_.start(std::move(options));
  } catch (const std::exception& error) {
    notice_ = error.what();
  }
}

void MRT2Keys::continueFromClip() {
  auto* g = GetUI();
  if (!g) return;
  WDL_String name, path;
  g->PromptForFile(name, path, EFileAction::Open, "wav", [this](const WDL_String& chosen, const WDL_String&) {
    if (!chosen.GetLength()) return;
    try {
      engine_.restart(readWavTail(std::filesystem::u8path(chosen.Get()), 20));
      notice_.clear();
    } catch (const std::exception& error) {
      notice_ = error.what();
    }
  });
}

void MRT2Keys::findModels() {
  checkedModel_ = GetParam(kModel)->Int();
  const auto files = modelFiles(static_cast<Mrt2>(checkedModel_));
  auto missing = [&](const std::filesystem::path& folder) {
    std::vector<ModelFile> list;
    std::error_code error;
    for (const auto& file : files)
      if (!std::filesystem::is_regular_file(folder / std::filesystem::u8path(file.localPath), error)) list.push_back(file);
    return list;
  };
  // An explicit choice wins, even when it lacks a file.
  try {
    models_ = environmentPath("MRT_MODELS_DIR");
    if (models_.empty()) {
      std::ifstream pointer(modelsPointer());
      std::string line;
      if (std::getline(pointer, line)) models_ = std::filesystem::u8path(line);
    }
    if (models_.empty()) {
      models_ = moduleDirectory() / "models";
      if (!missing(models_).empty()) models_ = modelsDirectory(PLUG_NAME);
    }
    missing_ = missing(models_);
  } catch (const std::exception& error) {
    missing_ = files;
    modelError_ = error.what();
  }
}

void MRT2Keys::chooseModels() {
  auto* g = GetUI();
  if (!g) return;
  WDL_String folder(utf8(models_).c_str());
  g->PromptForDirectory(folder, [this](const WDL_String&, const WDL_String& chosen) {
    if (!chosen.GetLength()) return;
    try {
      const auto pointer = modelsPointer();
      std::filesystem::create_directories(pointer.parent_path());
      std::ofstream file(pointer, std::ios::trunc);
      file << chosen.Get() << '\n';
      if (!file.flush()) throw std::runtime_error("Could not save the models folder");
      notice_.clear();
      modelError_.clear();
    } catch (const std::exception& error) {
      notice_ = error.what();
    }
    findModels();
  });
}

Preset MRT2Keys::currentPreset() const {
  Preset preset;
  auto put = [&](int param) { preset.values[lower(GetParam(param)->GetName())] = GetParam(param)->Value(); };
  for (const int param : presetChoices) put(param);
  for (int param = kStyleGuidance; param <= kTopK; ++param) put(param);
  for (int row = 0; row < maxStyles; ++row)
    if (styleVisible_[row]) preset.styles.push_back({GetParam(kStyleWeight + row)->Int(), prompts_[row].text});
  return preset;
}

void MRT2Keys::applyPreset(const Preset& preset) {
  // The host hears each change, so it can record it and mark the set as changed.
  auto set = [&](int param, double value) {
    const double normalized = GetParam(param)->ToNormalized(value);
    BeginInformHostOfParamChangeFromUI(param);
    SendParameterValueFromUI(param, normalized);
    EndInformHostOfParamChangeFromUI(param);
    if (auto* g = GetUI()) g->ForControlWithParam(param, [normalized](IControl* control) { control->SetValueFromDelegate(normalized); });
  };
  auto apply = [&](int param) {
    const auto value = preset.values.find(lower(GetParam(param)->GetName()));
    set(param, value == preset.values.end() ? GetParam(param)->GetDefault() : value->second);
  };
  for (const int param : presetChoices) apply(param);
  for (int param = kStyleGuidance; param <= kTopK; ++param) apply(param);
  for (int row = 0; row < maxStyles; ++row) {
    styleVisible_[row] = row < static_cast<int>(preset.styles.size());
    prompts_[row].text = styleVisible_[row] ? preset.styles[row].text : std::string{};
    if (styleVisible_[row]) set(kStyleWeight + row, preset.styles[row].weight);
  }
  OnRestoreState();
}

void MRT2Keys::loadPreset(const std::filesystem::path& path) {
  try {
    applyPreset(readPreset(path));
    presetName_ = utf8(path.stem());
    presetBaseline_ = formatPreset(currentPreset());
    notice_.clear();
  } catch (const std::exception& error) {
    notice_ = error.what();
  }
}

void MRT2Keys::fillPresetMenu(IPopupMenu& menu) {
  presetMenuFiles_.clear();
  try {
    presetMenuFiles_ = listPresets(presetsFolder());
  } catch (const std::exception&) {
  }
  for (const auto& path : presetMenuFiles_) {
    const auto name = utf8(path.stem());
    menu.AddItem(name.c_str(), -1, name == presetName_ ? IPopupMenu::Item::kChecked : IPopupMenu::Item::kNoFlags);
  }
  if (presetMenuFiles_.empty()) menu.AddItem("no presets saved yet", -1, IPopupMenu::Item::kDisabled);
  menu.AddSeparator();
  menu.AddItem("save preset...");
}

void MRT2Keys::choosePresetMenuItem(int item) {
  const int files = static_cast<int>(presetMenuFiles_.size());
  if (item < files) loadPreset(presetMenuFiles_[item]);
  else if (item == std::max(files, 1) + 1) savePreset(); // after the files, or the empty note, and the separator
}

void MRT2Keys::savePreset() {
  auto* g = GetUI();
  if (!g) return;
  try {
    const auto directory = presetsFolder();
    std::filesystem::create_directories(directory);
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
        notice_.clear();
      } catch (const std::exception& error) {
        notice_ = error.what();
      }
    });
  } catch (const std::exception& error) {
    notice_ = error.what();
  }
}

void MRT2Keys::updatePresetLabel() {
  const auto label = presetName_.empty() ? std::string("no preset") :
                     presetName_ + (formatPreset(currentPreset()) == presetBaseline_ ? "" : " *");
  static_cast<ui::MenuButton*>(GetUI()->GetControlWithTag(kPresetName))->SetLabel(label.c_str());
}

void MRT2Keys::OnReset() {
  rateOkay_ = std::abs(GetSampleRate() - sampleRate) < 1.;
  if (!rateOkay_) {
    recorder_.finish();
    engine_.stop();
  }
}

void MRT2Keys::OnIdle() {
  // Automation changes the parameters without touching the controls.
  const auto next = controls();
  const auto same = [](const KeysControls& a, const KeysControls& b) {
    return a.temperature == b.temperature && a.topK == b.topK && a.styleGuidance == b.styleGuidance &&
           a.noteGuidance == b.noteGuidance && a.drumGuidance == b.drumGuidance && a.drums == b.drums &&
           a.onlyMyNotes == b.onlyMyNotes && a.strike == b.strike && a.pulseBeats == b.pulseBeats && a.bufferFrames == b.bufferFrames;
  };
  if (!same(next, publishedControls_)) {
    publishedControls_ = next;
    engine_.setControls(next);
  }
  for (int row = 0; row < maxStyles; ++row) {
    if (GetParam(kStyleWeight + row)->Int() != publishedWeights_[row]) {
      publishStyles();
      break;
    }
  }
  bool downloaded = false;
  std::string outcome;
  if (downloader_.takeResult(downloaded, outcome)) {
    modelError_ = downloaded ? std::string{} : outcome;
    findModels();
  }
  if (GetParam(kModel)->Int() != checkedModel_) findModels();
  const bool downloading = downloader_.busy();

  auto* g = GetUI();
  if (!g || !g->GetControlWithTag(kFooter)) return;
  updatePresetLabel();
  const auto phase = engine_.phase();
  const bool idle = phase == Phase::stopped || phase == Phase::failed;
  const bool live = phase == Phase::live;
  std::string status = "ready to play on this computer";
  const char* button = "start";
  if (!missing_.empty()) status = downloading ? "downloading the models..." : "download the MRT2 models to start, or choose a folder that has them";
  if (!rateOkay_) status = hostedPlugin ? "set the host's sample rate to 48 kHz" : "select 48 kHz in File > Preferences";
  if (phase == Phase::connecting) { status = "loading MRT2..."; button = "cancel"; }
  if (phase == Phase::closing) status = "stopping...";
  if (live) {
    status = engine_.restarting() ? "starting afresh..." : "live on this computer (" + engine_.device() + "). play some keys.";
    button = "stop";
  }
  const auto take = recorder_.phase();
  auto error = notice_;
  if (error.empty() && take == TakePhase::failed) error = recorder_.error();
  if (error.empty() && (phase == Phase::failed || live)) error = engine_.message();
  setText(*g, kStatus, error.empty() ? status : error, !error.empty() ? ui::Red() : live ? ui::Green() : COLOR_WHITE);

  char meters[160];
  // A note waits for the next block, half of one on average, then the buffer,
  // the decoder's block and MRT2's own attack.
  std::snprintf(meters, sizeof(meters), "output %.0f%%     block %.1f of 40 ms     missed output blocks %d     key to sound about %.0f ms",
                outputPeak_.load() * 100, engine_.blockTimeTenths() / 10., engine_.missed(), GetParam(kBuffer)->Value() + 20 + 40 + 28);
  static_cast<Text*>(g->GetControlWithTag(kMeter))->SetStr(meters);

  const auto folder = utf8(models_);
  int64_t needed = 0;
  for (const auto& file : missing_) needed += file.bytes;
  setText(*g, kModelStatus, downloading ? downloader_.status() : !modelError_.empty() ? modelError_ : missing_.empty() ? "models ready" :
          std::string(modelNames[checkedModel_]) + " needs " + humanBytes(needed) + " from Hugging Face",
          !downloading && !modelError_.empty() ? ui::Red() : !downloading && missing_.empty() ? ui::Green() : COLOR_WHITE);
  g->GetControlWithTag(kModelStatus)->SetTooltip(("Models are in " + folder).c_str());
  auto* download = static_cast<ui::Button*>(g->GetControlWithTag(kDownload));
  const auto downloadLabel = downloading ? std::string("cancel") : missing_.empty() ? "downloaded" : "download " + humanBytes(needed);
  download->SetLabel(downloadLabel.c_str());
  download->SetActive(downloading);
  download->SetDisabled(!downloading && (missing_.empty() || !idle || models_.empty()));
  g->GetControlWithTag(kModelsFolder)->SetDisabled(!idle || downloading);
  if (hostedPlugin) {
    char text[48];
    std::snprintf(text, sizeof(text), "%.1f bpm from the host", tempo());
    static_cast<Text*>(g->GetControlWithTag(kTempoControl))->SetStr(text);
  }
  auto* transport = static_cast<ui::Button*>(g->GetControlWithTag(kTransport));
  transport->SetLabel(button);
  transport->SetActive(live);
  transport->SetDisabled(phase == Phase::closing || (idle && (!rateOkay_ || !missing_.empty() || downloading)));
  g->GetControlWithTag(kModelControl)->SetDisabled(!idle || downloading);
  g->GetControlWithTag(kDeviceControl)->SetDisabled(!idle);
  for (const int tag : {kForget, kCountIn, kClip}) g->GetControlWithTag(tag)->SetDisabled(!live || engine_.restarting());
  auto* record = static_cast<ui::Button*>(g->GetControlWithTag(kRecord));
  record->SetLabel(take == TakePhase::recording ? "finish take" : take == TakePhase::saving ? "saving take..." : "record");
  record->SetActive(take == TakePhase::recording);
  record->SetDisabled(take == TakePhase::saving || (take != TakePhase::recording && !live));
}

void MRT2Keys::ProcessMidiMsg(const IMidiMsg& msg) {
  const auto pitch = static_cast<uint8_t>(std::max(msg.NoteNumber(), 0));
  switch (msg.StatusMsg()) {
    case IMidiMsg::kNoteOn:
      engine_.note({msg.Velocity() ? NoteEvent::on : NoteEvent::off, pitch});
      break;
    case IMidiMsg::kNoteOff:
      engine_.note({NoteEvent::off, pitch});
      break;
    case IMidiMsg::kControlChange:
      if (msg.ControlChangeIdx() == IMidiMsg::kSustainOnOff)
        engine_.note({msg.ControlChange(IMidiMsg::kSustainOnOff) >= .5 ? NoteEvent::pedalDown : NoteEvent::pedalUp});
      else if (msg.ControlChangeIdx() == IMidiMsg::kAllNotesOff || static_cast<int>(msg.ControlChangeIdx()) == 120)
        engine_.note({NoteEvent::allOff});
      break;
    default:
      break;
  }
}

void MRT2Keys::ProcessBlock(sample**, sample** outputs, int frames) {
  const double bpm = hostedPlugin ? (GetTempo() > 0 ? GetTempo() : 120.) : GetParam(kTempo)->Value();
  hostTempo_ = bpm;
  if (hostedPlugin && GetTransportIsRunning()) beat_ = GetPPQPos();
  const bool offline = GetRenderingOffline() && engine_.phase() == Phase::live;
  const bool recording = recorder_.phase() == TakePhase::recording;
  const auto gain = DBToAmp(GetParam(kVolume)->Value());
  float peak = outputPeak_.load() * static_cast<float>(std::exp(-frames / (.3 * sampleRate)));
  constexpr int chunk = 512;
  std::array<float, 2 * chunk> buffer;
  for (int done = 0; done < frames;) {
    const int count = std::min(chunk, frames - done);
    // A bounce can run faster than MRT2, so wait for it there.
    for (int waited = 0; offline && !engine_.ready(count) && waited < 2000 && engine_.phase() == Phase::live; ++waited)
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    engine_.render(buffer.data(), count, beat_, bpm);
    for (int i = 0; i < count; ++i) {
      for (int channel = 0; channel < 2; ++channel) {
        const float value = buffer[2 * i + channel];
        const auto out = gain * value;
        peak = std::max(peak, static_cast<float>(std::abs(out)));
        outputs[channel][done + i] = hostedPlugin ? out : std::clamp<sample>(out, -1., 1.);
        take_[2 * taken_ + channel] = static_cast<int16_t>(32767.f * std::clamp(value, -1.f, 1.f));
      }
      if (++taken_ == framesPerPacket) {
        // The recorder averages its two inputs.
        if (recording) recorder_.append(take_, &take_);
        taken_ = 0;
      }
    }
    beat_ += count * bpm / 60. / sampleRate;
    done += count;
  }
  outputPeak_ = peak;
}

bool MRT2Keys::SerializeState(IByteChunk& chunk) const {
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

int MRT2Keys::UnserializeState(const IByteChunk& chunk, int startPos) {
  int version = 0;
  int position = chunk.Get(&version, startPos);
  if (position < 0 || version != stateVersion) return -1;
  for (int row = 0; row < maxStyles && position >= 0; ++row) {
    int visible = 0;
    WDL_String text;
    position = chunk.Get(&visible, position);
    if (position >= 0) position = chunk.GetStr(text, position);
    if (position < 0) break;
    styleVisible_[row] = visible != 0;
    prompts_[row].text = text.Get();
  }
  WDL_String name, baseline;
  if (position >= 0) position = chunk.GetStr(name, position);
  if (position >= 0) position = chunk.GetStr(baseline, position);
  if (position < 0) return position;
  presetName_ = name.Get();
  presetBaseline_ = baseline.Get();
  return UnserializeParams(chunk, position);
}

void MRT2Keys::OnRestoreState() {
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
