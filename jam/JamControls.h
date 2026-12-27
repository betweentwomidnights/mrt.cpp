#pragma once
// The controls the jam plug-ins share: black panels, red accents, white text and
// lowercase labels. The palette matches SA3UITheme.h in sa3-iplug2-demo.
#include "IControls.h"

#include <algorithm>
#include <functional>
#include <string>

namespace ui {

using namespace iplug;
using namespace igraphics;

inline constexpr const char* font = "Roboto-Regular";
inline constexpr float corner = 4.f;

// A product's config.h can enlarge all the text. The sizes in the code are
// before scaling, and the strips that hold small labels grow with them.
#ifndef JAM_TEXT_SCALE
#define JAM_TEXT_SCALE 1.f
#endif
inline constexpr float textScale = JAM_TEXT_SCALE;
inline constexpr float labelHeight = 16.f * textScale;
inline constexpr float labelPitch = 18.f * textScale;

inline IColor Background() { return IColor(255, 0, 0, 0); }
inline IColor PanelDark() { return IColor(255, 8, 8, 8); }
inline IColor Frame() { return IColor(255, 68, 68, 68); }
inline IColor FrameSoft() { return IColor(255, 38, 38, 38); }
inline IColor Red() { return IColor(255, 230, 32, 32); }
inline IColor Green() { return IColor(255, 72, 210, 120); }
inline IColor TextDim() { return IColor(255, 165, 165, 165); }
inline IColor TextFaint() { return IColor(255, 105, 105, 105); }
inline IColor ButtonFill() { return IColor(255, 16, 16, 16); }
inline IColor DisabledFill() { return IColor(255, 12, 12, 12); }

inline IText Label(float size = 11.f, const IColor& color = TextDim(), EAlign align = EAlign::Near) {
  return IText(size * textScale, color, font, align, EVAlign::Middle);
}

// The longest start of text that fits in width, marked with dots when cut.
inline std::string FitText(IGraphics& g, const IText& style, const std::string& text, float width) {
  IRECT measured;
  if (g.MeasureText(style, text.c_str(), measured) <= width) return text;
  size_t low = 0, high = text.size();
  while (low < high) {
    const size_t middle = (low + high + 1) / 2;
    if (g.MeasureText(style, (text.substr(0, middle) + "...").c_str(), measured) <= width) low = middle;
    else high = middle - 1;
  }
  while (low > 0 && low < text.size() && (static_cast<unsigned char>(text[low]) & 0xC0) == 0x80) --low;
  return text.substr(0, low) + "...";
}

inline void DrawDice(IGraphics& g, const IRECT& bounds, const IColor& color) {
  const IRECT b = bounds.GetCentredInside(std::min(bounds.W(), bounds.H()) - 14.f);
  g.DrawRoundRect(color, b, 2.f, nullptr, 1.7f);
  const float r = std::max(1.2f, b.W() * 0.06f);
  for (const auto [x, y] : {std::pair{.3f, .3f}, {.7f, .3f}, {.5f, .5f}, {.3f, .7f}, {.7f, .7f}})
    g.FillCircle(color, b.L + b.W() * x, b.T + b.H() * y, r);
}

// A red-bordered button that fills red under the mouse. An active button,
// such as Stop while a session runs, stays filled.
class Button : public IControl {
public:
  enum class Icon { none, dice };

  Button(IActionFunction action, const char* label, Icon icon = Icon::none, float textSize = 14.f)
      : IControl(IRECT(), std::move(action)), label_(label), icon_(icon), textSize_(textSize) {}

  void SetLabel(const char* label) {
    if (label_ == label) return;
    label_ = label;
    SetDirty(false);
  }

  void SetActive(bool active) {
    if (active_ == active) return;
    active_ = active;
    SetDirty(false);
  }

  void Draw(IGraphics& g) override {
    const bool enabled = !IsDisabled();
    const bool filled = enabled && (active_ || GetMouseIsOver());
    const IColor text = !enabled ? TextFaint() : filled ? COLOR_BLACK : COLOR_WHITE;
    g.FillRoundRect(!enabled ? DisabledFill() : filled ? Red() : ButtonFill(), mRECT, corner);
    g.DrawRoundRect(enabled ? Red() : TextFaint(), mRECT, corner);
    if (icon_ == Icon::dice) DrawDice(g, mRECT, text);
    else {
      const IText style = Label(textSize_, text, EAlign::Center);
      g.DrawText(style, FitText(g, style, label_, mRECT.W() - 12.f).c_str(), mRECT.GetPadded(-4.f));
    }
  }

  void OnMouseDown(float, float, const IMouseMod& mod) override {
    if (!mod.L) return;
    if (auto action = GetActionFunction()) action(this);
  }

private:
  std::string label_;
  Icon icon_;
  float textSize_;
  bool active_ = false;
};

// A button that opens a menu. fill builds the menu each time it opens, so it
// lists what is current, and chosen gets the index of the item picked.
class MenuButton : public Button {
public:
  MenuButton(std::function<void(IPopupMenu&)> fill, std::function<void(int)> chosen, float textSize = 13.f)
      : Button(nullptr, "", Icon::none, textSize), fill_(std::move(fill)), chosen_(std::move(chosen)) {}

  void OnMouseDown(float, float, const IMouseMod& mod) override {
    if (!mod.L || !fill_) return;
    menu_.Clear();
    fill_(menu_);
    if (menu_.NItems()) GetUI()->CreatePopupMenu(*this, menu_, mRECT);
  }

  void OnPopupMenuSelection(IPopupMenu* menu, int) override {
    if (menu && chosen_ && menu->GetChosenItemIdx() >= 0) chosen_(menu->GetChosenItemIdx());
  }

private:
  std::function<void(IPopupMenu&)> fill_;
  std::function<void(int)> chosen_;
  IPopupMenu menu_;
};

// A choice parameter under a small label. Choices that fit side by side are
// segments; longer lists open a menu.
class Choice : public IControl {
public:
  Choice(int param, const char* label) : IControl(IRECT(), param), label_(label) {
    DisablePrompt(false); // iPlug2 otherwise ignores the menu
  }

  void Draw(IGraphics& g) override {
    const bool enabled = !IsDisabled();
    g.DrawText(Label(11.f, enabled ? TextDim() : TextFaint()), label_.c_str(), labelRect());
    const IRECT box = boxRect();
    const auto* param = GetParam();
    const int count = param->NDisplayTexts();
    const int chosen = param->Int();
    segmented_ = fits(g, box, count);
    if (segmented_) {
      for (int i = 0; i < count; ++i) {
        const IRECT segment = segmentRect(box, count, i);
        const bool on = i == chosen;
        g.FillRoundRect(!enabled ? DisabledFill() : on ? Red() : ButtonFill(), segment, 3.f);
        g.DrawRoundRect(!enabled ? FrameSoft() : on ? Red() : Frame(), segment, 3.f);
        g.DrawText(Label(11.f, !enabled ? TextFaint() : on ? COLOR_BLACK : COLOR_WHITE, EAlign::Center),
                   lower(param->GetDisplayText(i)).c_str(), segment);
      }
      return;
    }
    const bool hovered = enabled && GetMouseIsOver();
    g.FillRoundRect(enabled ? ButtonFill() : DisabledFill(), box, 3.f);
    g.DrawRoundRect(!enabled ? FrameSoft() : hovered ? Red() : Frame(), box, 3.f);
    const IRECT caret = box.GetFromRight(22.f);
    const IText text = Label(12.f, enabled ? COLOR_WHITE : TextFaint());
    g.DrawText(text, FitText(g, text, lower(param->GetDisplayText(chosen)), box.W() - 34.f).c_str(),
               box.GetReducedFromLeft(9.f).GetReducedFromRight(22.f));
    const float x = caret.MW(), y = caret.MH();
    g.FillTriangle(enabled ? Red() : TextFaint(), x - 4.f, y - 2.f, x + 4.f, y - 2.f, x, y + 3.f);
  }

  void OnMouseDown(float x, float y, const IMouseMod& mod) override {
    if (!mod.L) return;
    const IRECT box = boxRect();
    if (!box.Contains(x, y)) return;
    const int count = GetParam()->NDisplayTexts();
    if (!segmented_) {
      PromptUserInput(box);
      return;
    }
    const int index = std::clamp(static_cast<int>((x - box.L + gap / 2) / (box.W() + gap) * count), 0, count - 1);
    SetValue(GetParam()->ToNormalized(index));
    SetDirty(true);
  }

private:
  static constexpr float gap = 4.f;

  static IRECT segmentRect(const IRECT& box, int count, int index) {
    const float width = (box.W() - gap * (count - 1)) / count;
    const float left = box.L + index * (width + gap);
    return IRECT(left, box.T, left + width, box.B);
  }

  static std::string lower(const char* text) {
    std::string result = text ? text : "";
    std::transform(result.begin(), result.end(), result.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return result;
  }

  IRECT labelRect() const { return mRECT.GetFromTop(labelHeight); }
  IRECT boxRect() const { return mRECT.GetReducedFromTop(labelPitch); }

  bool fits(IGraphics& g, const IRECT& box, int count) const {
    if (count < 2 || count > 3) return false;
    IRECT measured;
    for (int i = 0; i < count; ++i)
      if (g.MeasureText(Label(11.f), lower(GetParam()->GetDisplayText(i)).c_str(), measured) > (box.W() - gap * (count - 1)) / count - 8.f)
        return false;
    return true;
  }

  std::string label_;
  bool segmented_ = false;
};

// A horizontal slider: a red fill and a white thumb, with the label and value
// above it. Without a label it is a compact row slider with the value beside it.
class Slider : public IControl {
public:
  Slider(int param, const char* label) : IControl(IRECT(), param), label_(label) {}

  void Draw(IGraphics& g) override {
    const bool enabled = !IsDisabled();
    WDL_String value;
    GetParam()->GetDisplay(value);
    std::string shown = value.Get();
    const std::string unit = GetParam()->GetLabel();
    if (!unit.empty()) shown += unit == "%" ? unit : " " + unit;
    const IRECT track = trackRect();
    if (label_.empty()) {
      g.DrawText(Label(11.f, enabled ? COLOR_WHITE : TextFaint(), EAlign::Far), shown.c_str(), mRECT.GetFromRight(valueWidth));
    } else {
      const IRECT top = mRECT.GetFromTop(labelHeight);
      g.DrawText(Label(11.f, enabled ? TextDim() : TextFaint()), label_.c_str(), top);
      g.DrawText(Label(11.f, enabled ? COLOR_WHITE : TextFaint(), EAlign::Far), shown.c_str(), top);
    }
    const IRECT bar(track.L, track.MH() - 2.f, track.R, track.MH() + 2.f);
    g.FillRoundRect(FrameSoft(), bar, 2.f);
    const float filled = track.L + track.W() * static_cast<float>(GetValue());
    g.FillRoundRect(enabled ? Red() : FrameSoft(), IRECT(bar.L, bar.T, filled, bar.B), 2.f);
    const bool hovered = enabled && GetMouseIsOver();
    g.FillCircle(enabled ? COLOR_WHITE : TextDim(), filled, track.MH(), hovered ? 7.f : 6.f);
  }

  void OnMouseDown(float x, float, const IMouseMod& mod) override {
    if (mod.L) setFrom(x);
  }

  void OnMouseDrag(float x, float, float, float, const IMouseMod& mod) override {
    if (mod.L) setFrom(x);
  }

  void OnMouseDblClick(float, float, const IMouseMod&) override {
    SetValueToDefault();
  }

  void OnMouseWheel(float, float, const IMouseMod& mod, float d) override {
    const double step = 1. / std::max(1., (GetParam()->GetMax() - GetParam()->GetMin()) / GetParam()->GetStep());
    SetValue(std::clamp(GetValue() + d * step * (mod.S ? 1. : 2.), 0., 1.));
    SetDirty(true);
  }

private:
  static constexpr float valueWidth = 38.f * textScale;

  IRECT trackRect() const {
    if (label_.empty()) return mRECT.GetReducedFromRight(valueWidth + 6.f).GetHPadded(-7.f);
    return mRECT.GetReducedFromTop(labelPitch).GetHPadded(-7.f);
  }

  void setFrom(float x) {
    const IRECT track = trackRect();
    SetValue(std::clamp((x - track.L) / std::max(1.f, track.W()), 0.f, 1.f));
    SetDirty(true);
  }

  std::string label_;
};

// A one-line style prompt that turns into a text entry when clicked.
class PromptField : public IEditableTextControl {
public:
  PromptField(const char* initial, std::function<void(const char*)> change)
      : IEditableTextControl(IRECT(), initial, Label(13.f, COLOR_WHITE).WithTEColors(PanelDark(), COLOR_WHITE)),
        change_(std::move(change)) {
    SetTextEntryLength(280);
    SetTooltip("Type a style, instrument, mood, or genre");
  }

  void Draw(IGraphics& g) override {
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
