
#include <pybind11/pybind11.h>

namespace py = pybind11;

void bind_dyn_emb_op(py::module &m);
void bind_torch_utils(py::module &m);

PYBIND11_MODULE(dynamicemb_extensions, m) {
  m.doc() = "DYNAMICEMB"; // Optional

  bind_dyn_emb_op(m);
  bind_torch_utils(m);
}
