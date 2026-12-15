#include "Presets.h"

#include "Platform.h"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <system_error>

namespace mrtjam {
namespace {

constexpr int presetVersion = 1;

std::string trim(const std::string& text) {
  const auto first = text.find_first_not_of(" \t\r\n");
  if (first == std::string::npos) return {};
  const auto last = text.find_last_not_of(" \t\r\n");
  return text.substr(first, last - first + 1);
}

// Numbers are written and read in the classic locale, so a host that sets a
// comma as the decimal separator cannot change a preset.
std::string number(double value) {
  std::ostringstream text;
  text.imbue(std::locale::classic());
  text << value;
  return text.str();
}

bool parseNumber(const std::string& text, double& value) {
  std::istringstream input(text);
  input.imbue(std::locale::classic());
  input >> value;
  return !input.fail() && (input >> std::ws).eof();
}

std::string lower(std::string text) {
  std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return text;
}

}

std::string formatPreset(const Preset& preset) {
  std::string text = "# MRTIPlug2 preset\nversion = " + std::to_string(presetVersion) + "\n";
  if (!preset.role.empty()) text += "role = " + preset.role + "\n";
  for (const auto& [name, value] : preset.values) text += name + " = " + number(value) + "\n";
  for (const auto& style : preset.styles) text += "style = " + std::to_string(style.weight) + " " + style.text + "\n";
  return text;
}

Preset parsePreset(const std::string& text) {
  Preset preset;
  bool versioned = false;
  std::istringstream lines(text);
  std::string line;
  while (std::getline(lines, line)) {
    line = trim(line);
    if (line.empty() || line[0] == '#') continue;
    const auto equals = line.find('=');
    if (equals == std::string::npos) continue;
    const auto key = lower(trim(line.substr(0, equals)));
    const auto value = trim(line.substr(equals + 1));
    if (key == "version") {
      double version = 0;
      versioned = parseNumber(value, version);
    } else if (key == "role") {
      preset.role = value;
    } else if (key == "style") {
      if (static_cast<int>(preset.styles.size()) >= maxStyles) continue;
      const auto space = value.find(' ');
      double weight = 0;
      if (!parseNumber(value.substr(0, space), weight)) continue;
      PresetStyle style;
      style.weight = std::clamp(static_cast<int>(weight + .5), 0, 100);
      if (space != std::string::npos) style.text = trim(value.substr(space + 1));
      preset.styles.push_back(std::move(style));
    } else {
      double number = 0;
      if (parseNumber(value, number)) preset.values[key] = number;
    }
  }
  if (!versioned) throw std::runtime_error("This is not an MRTIPlug2 preset");
  return preset;
}

Preset readPreset(const std::filesystem::path& path) {
  std::ifstream file(path, std::ios::binary);
  if (!file) throw std::runtime_error("Could not open " + utf8(path.filename()));
  std::ostringstream text;
  text << file.rdbuf();
  return parsePreset(text.str());
}

void writePreset(const std::filesystem::path& path, const Preset& preset) {
  std::filesystem::create_directories(path.parent_path());
  auto temporary = path;
  temporary += ".part";
  {
    std::ofstream file(temporary, std::ios::binary | std::ios::trunc);
    file << formatPreset(preset);
    if (!file.flush()) throw std::runtime_error("Could not write " + utf8(path.filename()));
  }
  std::error_code error;
  std::filesystem::rename(temporary, path, error);
  if (error) {
    std::filesystem::remove(temporary, error);
    throw std::runtime_error("Could not save " + utf8(path.filename()));
  }
}

std::filesystem::path presetsDirectory() { return documentsDirectory() / "MRTIPlug2" / "Presets"; }

std::vector<std::filesystem::path> listPresets(const std::filesystem::path& directory) {
  std::vector<std::filesystem::path> presets;
  std::error_code error;
  for (std::filesystem::directory_iterator entry(directory, error), end; !error && entry != end; entry.increment(error)) {
    const auto& path = entry->path();
    if (entry->is_regular_file(error) && lower(utf8(path.extension())) == std::string(".") + presetExtension)
      presets.push_back(path);
  }
  std::sort(presets.begin(), presets.end(), [](const auto& a, const auto& b) {
    return lower(utf8(a.stem())) < lower(utf8(b.stem()));
  });
  return presets;
}

}
