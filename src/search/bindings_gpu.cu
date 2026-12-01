// Python glue for NaiveSearchGPU. Build: see README snippet below.
//
// Linux:
//   nvcc -O3 -std=c++17 --fmad=false -shared -Xcompiler -fPIC \
//        $(python -m pybind11 --includes) bindings_gpu.cu \
//        -o naive_search_gpu$(python3-config --extension-suffix)
//
// Windows (x64 Native Tools prompt, so MSVC is on PATH):
//   nvcc -O3 -std=c++17 --fmad=false -shared bindings_gpu.cu -o naive_search_gpu.pyd
//        -I <pybind11 include dir> -I <python include dir> -L <python libs dir>
//   (get the include dirs from:  uv run python -m pybind11 --includes)
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <stdexcept>

#include "naive_search_gpu.cuh"

namespace py = pybind11;

using FloatArray = py::array_t<float, py::array::c_style | py::array::forcecast>;
using MaskArray = py::array_t<uint32_t, py::array::c_style | py::array::forcecast>;

PYBIND11_MODULE(naive_search_gpu, m) {
    py::class_<NaiveSearchGPU>(m, "NaiveSearchGPU")
        .def(py::init([](FloatArray vectors, MaskArray masks) {
                 if (vectors.ndim() != 2 || masks.ndim() != 2 || vectors.shape(0) != masks.shape(0))
                     throw std::invalid_argument("expected vectors (N, D) and masks (N, W)");
                 return new NaiveSearchGPU(vectors.data(), masks.data(), (int)vectors.shape(0),
                                           (int)vectors.shape(1), (int)masks.shape(1));
             }),
             py::arg("vectors"), py::arg("masks"))
        .def("search",
             [](NaiveSearchGPU &self, FloatArray query, MaskArray query_mask, int k) {
                 if (query.size() != self.dim() || query_mask.size() != self.words())
                     throw std::invalid_argument("query must have D values, query_mask W words");
                 std::vector<int> ids(k > 0 ? k : 0);
                 std::vector<float> scores(ids.size());
                 int found = self.search(query.data(), query_mask.data(), k, ids.data(), scores.data());
                 ids.resize(found);
                 scores.resize(found);
                 return py::make_tuple(ids, scores);
             },
             py::arg("query"), py::arg("query_mask"), py::arg("k"));
}
