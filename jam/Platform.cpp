#include "Platform.h"

#include <cstdlib>
#include <stdexcept>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <shlobj.h>
#else
#include <dlfcn.h>
#include <pwd.h>
#include <unistd.h>
#endif

namespace mrtjam {

#if defined(_WIN32)
namespace {
std::wstring wide(const char* text) {
  const int size = MultiByteToWideChar(CP_UTF8, 0, text, -1, nullptr, 0);
  std::wstring result(size > 0 ? size - 1 : 0, L'\0');
  if (size > 1) MultiByteToWideChar(CP_UTF8, 0, text, -1, result.data(), size);
  return result;
}

std::filesystem::path knownFolder(const KNOWNFOLDERID& id, const char* name) {
  PWSTR folder = nullptr;
  if (FAILED(SHGetKnownFolderPath(id, KF_FLAG_DEFAULT, nullptr, &folder))) {
    CoTaskMemFree(folder);
    throw std::runtime_error(std::string("Could not find your ") + name + " folder");
  }
  std::filesystem::path result(folder);
  CoTaskMemFree(folder);
  return result;
}
}

std::filesystem::path environmentPath(const char* name) {
  const auto variable = wide(name);
  const DWORD capacity = GetEnvironmentVariableW(variable.c_str(), nullptr, 0);
  if (!capacity) return {};
  std::wstring value(capacity, L'\0');
  const auto size = GetEnvironmentVariableW(variable.c_str(), value.data(), capacity);
  if (!size || size >= capacity) return {};
  value.resize(size);
  return value;
}

std::filesystem::path moduleDirectory() {
  static const wchar_t anchor = 0;
  HMODULE module = nullptr;
  if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                          &anchor, &module))
    throw std::runtime_error("Could not find this program's folder");
  std::vector<wchar_t> path(1024);
  for (;;) {
    const DWORD size = GetModuleFileNameW(module, path.data(), static_cast<DWORD>(path.size()));
    if (!size) throw std::runtime_error("Could not find this program's folder");
    if (size < path.size()) return std::filesystem::path(std::wstring(path.data(), size)).parent_path();
    path.resize(path.size() * 2);
  }
}

std::filesystem::path applicationDataDirectory(const std::string& product) {
  return knownFolder(FOLDERID_LocalAppData, "local application data") / std::filesystem::u8path(product);
}

std::filesystem::path musicDirectory() { return knownFolder(FOLDERID_Music, "Music"); }
std::filesystem::path documentsDirectory() { return knownFolder(FOLDERID_Documents, "Documents"); }
#else
std::filesystem::path environmentPath(const char* name) {
  const char* value = std::getenv(name);
  return value ? std::filesystem::u8path(value) : std::filesystem::path{};
}

std::filesystem::path moduleDirectory() {
  Dl_info info{};
  if (!dladdr(reinterpret_cast<const void*>(&moduleDirectory), &info) || !info.dli_fname)
    throw std::runtime_error("Could not find this program's folder");
  return std::filesystem::u8path(info.dli_fname).parent_path();
}

namespace {
std::filesystem::path home() {
  if (const char* value = std::getenv("HOME"); value && *value) return std::filesystem::u8path(value);
  if (const passwd* user = getpwuid(getuid()); user && user->pw_dir) return std::filesystem::u8path(user->pw_dir);
  throw std::runtime_error("Could not find your home folder");
}
}

std::filesystem::path applicationDataDirectory(const std::string& product) {
#if defined(__APPLE__)
  return home() / "Library" / "Application Support" / std::filesystem::u8path(product);
#else
  const auto data = environmentPath("XDG_DATA_HOME");
  return (data.empty() ? home() / ".local" / "share" : data) / std::filesystem::u8path(product);
#endif
}

std::filesystem::path musicDirectory() { return home() / "Music"; }
std::filesystem::path documentsDirectory() { return home() / "Documents"; }
#endif

std::string environmentText(const char* name) { return utf8(environmentPath(name)); }

std::string utf8(const std::filesystem::path& path) {
  const auto text = path.u8string();
  return std::string(text.begin(), text.end());
}

}
