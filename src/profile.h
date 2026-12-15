#pragma once

#ifdef MRT_HAS_NVTX
#include <nvtx3/nvToolsExt.h>
#endif

namespace mrt {

// The innermost open range, which MRT_PROFILE_OPS uses to group graph nodes.
inline thread_local const char * profile_label = "";

class ProfileRange {
public:
    explicit ProfileRange(const char * name) : outer_(profile_label) {
        profile_label = name;
#ifdef MRT_HAS_NVTX
        nvtxRangePushA(name);
#else
        (void) name;
#endif
    }

    ~ProfileRange() {
        profile_label = outer_;
#ifdef MRT_HAS_NVTX
        nvtxRangePop();
#endif
    }

    ProfileRange(const ProfileRange &) = delete;
    ProfileRange & operator=(const ProfileRange &) = delete;

private:
    const char * outer_;
};

}  // namespace mrt
