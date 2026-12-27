// Downloads and checks MRTIPlug2Embedded's or MRT2Keys' models the way their
// download buttons do, for a headless check or to fetch them before first launch.
#include "ModelStore.h"
#include "Platform.h"

#include <chrono>
#include <cstdio>
#include <iostream>
#include <string_view>

using namespace mrtjam;
using namespace std::chrono_literals;

int main(int argc, char** argv) {
  std::vector<ModelFile> files = modelFiles(Quant::q4);
  std::string product = "MRTIPlug2Embedded", name = quantName(Quant::q4);
  auto keys = [&](Mrt2 model, const char* label) {
    files = modelFiles(model);
    product = "MRT2Keys";
    name = label;
  };
  std::filesystem::path models;
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg = argv[i];
    if (arg == "--q8") {
      files = modelFiles(Quant::q8);
      name = quantName(Quant::q8);
    } else if (arg == "--mrt2-base-q8") keys(Mrt2::baseQ8, "MRT2 base Q8_0");
    else if (arg == "--mrt2-base-q4") keys(Mrt2::baseQ4, "MRT2 base Q4_K_M");
    else if (arg == "--mrt2-small") keys(Mrt2::smallQ8, "MRT2 small Q8_0");
    else if (arg == "--dir" && i + 1 < argc) models = std::filesystem::u8path(argv[++i]);
    else {
      std::cerr << "Usage: mrt-jam-models [--q8 | --mrt2-base-q8 | --mrt2-base-q4 | --mrt2-small] [--dir models-folder]\n"
                   "Fetches MRT3 for MRTIPlug2Embedded, or MRT2 for MRT2Keys. Without --dir, uses the app's own folder.\n";
      return 1;
    }
  }
  try {
    if (models.empty()) models = modelsDirectory(product);
    std::cout << utf8(models) << ": " << name << " needs " << humanBytes(missingBytes(models, files)) << '\n';
    ModelDownloader downloader;
    downloader.start(models, files);
    std::string last;
    while (downloader.busy()) {
      std::this_thread::sleep_for(1s);
      if (auto status = downloader.status(); status != last) std::cout << (last = status) << '\n';
    }
    bool ok = false;
    std::string message;
    downloader.takeResult(ok, message);
    std::cout << message << '\n';
    return ok && missingBytes(models, files) == 0 ? 0 : 1;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
