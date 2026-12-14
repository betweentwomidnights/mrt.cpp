// Downloads and checks MRTIPlug2Embedded's models the way its download button
// does, for a headless check or to fetch them before first launch.
#include "ModelStore.h"
#include "Platform.h"

#include <chrono>
#include <cstdio>
#include <iostream>
#include <string_view>

using namespace mrtjam;
using namespace std::chrono_literals;

int main(int argc, char** argv) {
  Quant quant = Quant::q4;
  std::filesystem::path models;
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg = argv[i];
    if (arg == "--q8") quant = Quant::q8;
    else if (arg == "--dir" && i + 1 < argc) models = std::filesystem::u8path(argv[++i]);
    else {
      std::cerr << "Usage: mrt-jam-models [--q8] [--dir models-folder]\n"
                   "Without --dir, uses MRTIPlug2Embedded's folder, as the app does.\n";
      return 1;
    }
  }
  try {
    if (models.empty()) models = modelsDirectory("MRTIPlug2Embedded");
    std::cout << utf8(models) << ": " << quantName(quant) << " needs " << humanBytes(missingBytes(models, quant)) << '\n';
    ModelDownloader downloader;
    downloader.start(models, quant);
    std::string last;
    while (downloader.busy()) {
      std::this_thread::sleep_for(1s);
      if (auto status = downloader.status(); status != last) std::cout << (last = status) << '\n';
    }
    bool ok = false;
    std::string message;
    downloader.takeResult(ok, message);
    std::cout << message << '\n';
    return ok && missingBytes(models, quant) == 0 ? 0 : 1;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
