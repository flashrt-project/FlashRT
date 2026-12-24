// The ends of a call, from and to the host's page-locked memory: pictures, token ids and noise on their way in, actions on their
// way out.
#include "../../fused_sm120/fused_transfers.cuh"

namespace flash_rt {
namespace fused {
namespace pi05 {
namespace transfers {

FUSED_KERNEL(copy, 256, uint32_t count, const char* input, char* output) {      // count: of 16 bytes
    copy_pieces(count, input, output);
}
FUSED_KERNEL(actions_to_host, 256, uint32_t count, const char* input, char* output, uint32_t* done) {       // count: up to 256
    hand_to_host<256>(count, input, output, done, [] { return 1u; });
}

}  // namespace transfers
}  // namespace pi05
}  // namespace fused
}  // namespace flash_rt
