#pragma once

#include <filesystem>
#include <string>

namespace mrtjam {

// An environment variable, or an empty value when it is unset.
std::filesystem::path environmentPath(const char* name);
std::string environmentText(const char* name);

// The folder holding the binary that contains this code: the app's
// executable, or a plug-in's module.
std::filesystem::path moduleDirectory();

// Per-user folders. Application data is %LOCALAPPDATA%\<product> on Windows
// and ~/Library/Application Support/<product> on macOS.
std::filesystem::path applicationDataDirectory(const std::string& product);
std::filesystem::path musicDirectory();
std::filesystem::path documentsDirectory();

// UTF-8 text of a path, for messages and the runtime's C strings.
std::string utf8(const std::filesystem::path& path);

}
