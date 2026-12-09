#pragma once

#ifdef MRT_HAS_NVTX
#include <nvtx3/nvToolsExt.h>
#endif

namespace mrt {

class ProfileRange {
public:
    explicit ProfileRange(const char * name) {
#ifdef MRT_HAS_NVTX
        nvtxRangePushA(name);
#else
        (void) name;
#endif
    }

    ~ProfileRange() {
#ifdef MRT_HAS_NVTX
        nvtxRangePop();
#endif
    }

    ProfileRange(const ProfileRange &) = delete;
    ProfileRange & operator=(const ProfileRange &) = delete;
};

}  // namespace mrt
