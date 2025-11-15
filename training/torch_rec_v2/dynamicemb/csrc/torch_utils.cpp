#include <chrono>
#include <pybind11/pybind11.h>

namespace py = pybind11;

namespace dyn_emb {
uint64_t GetDeviceTimestamp() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::high_resolution_clock::now().time_since_epoch()
    ).count();
}
} // namespace dyn_emb

// PYTHON WRAP
void bind_torch_utils(py::module &m) {
    m.def("device_timestamp", &dyn_emb::GetDeviceTimestamp, "Get device timestamp in nanoseconds");
}
