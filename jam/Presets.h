#pragma once

#include <array>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

#include "SparkStream.h"

namespace mrtjam {

// A preset is what MRT3 plays: the style prompts, the role and the sound
// controls. Routing, levels and the model stay as they are, so a preset never
// changes which track MRT3 hears or how loud it is.
//
// Presets are small UTF-8 text files, one setting per line, so they can be
// read, shared and edited by hand. Values are stored in their own units and
// keyed by name, so a preset survives new settings being added.
struct PresetStyle {
  int weight = 100;
  std::string text;
};

struct Preset {
  std::string role;                     // the role's display name, such as "Drums"
  std::map<std::string, double> values; // sound controls by name, such as "temperature"
  std::vector<PresetStyle> styles;      // the rows shown, at most maxStyles
};

inline constexpr const char* presetExtension = "mrtpreset";

std::string formatPreset(const Preset& preset);
// Throws if the text is not a preset.
Preset parsePreset(const std::string& text);

Preset readPreset(const std::filesystem::path& path);
// Writes beside the target and renames over it, so a failed save keeps the old file.
void writePreset(const std::filesystem::path& path, const Preset& preset);

// Documents/MRTIPlug2/Presets, shared by MRTIPlug2Demo and MRTIPlug2Embedded.
std::filesystem::path presetsDirectory();
// The presets in a folder, sorted by name without regard to case.
std::vector<std::filesystem::path> listPresets(const std::filesystem::path& directory);

}
