#include "GreenPeas/QEC/ErrorAnalysis/ErrorAnalysis.pybind.hpp"

#include "GreenPeas/QEC/ErrorAnalysis/Driver.hpp"
#include "GreenPeas/QEC/Shims/Stim.pybind.hpp"

namespace py = pybind11;

namespace gp::pybind {

void bindDriver(py::module_ &error_analysis) {
  py::class_<HostDriver>(error_analysis, "Driver")
      .def_property_readonly_static("backend",
                                    [](py::object) { return "stim"; })
      .def(
          "compile_detector_error_model",
          [](HostDriver &driver, const py::object &circuit) {
            return demToPython(
                driver.compileDetectorErrorModel(circuitFromPython(circuit)));
          },
          py::arg("circuit"))
      .def("compile_detector_error_model", [](const HostDriver &driver) {
        return demToPython(driver.compileDetectorErrorModel());
      });

  error_analysis.def(
      "get_driver",
      [](const py::object &circuit, CorrelationLevel correlation_level) {
        return HostDriver::fromStimCircuit(circuitFromPython(circuit),
                                           correlation_level);
      },
      py::arg("circuit"),
      py::arg("correlation_level") = CorrelationLevel::L2);
}

} // namespace gp::pybind
