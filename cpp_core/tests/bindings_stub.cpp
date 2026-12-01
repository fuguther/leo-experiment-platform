#include <pybind11/pybind11.h>

PYBIND11_MODULE(_leo_core, module) {
    module.doc() = "Phase 1: compile and import probe";
    module.attr("contract_only") = true;
}
