#include <pybind11/pybind11.h>
#include <pybind11/stl.h> // Permet les conversions automatiques de listes/tuples
#include "PerfectMatching.h"

namespace py = pybind11;

PYBIND11_MODULE(_core, m) {
    m.doc() = "Wrapper Python pour l'algorithme Blossom V de Kolmogorov";

    py::class_<PerfectMatching>(m, "PerfectMatching")
        // Constructeur : prend le nombre de sommets et d'arêtes
        .def(py::init<int, int>(), py::arg("node_num"), py::arg("edge_num"))
        
        // Ajouter une arête : AddEdge(u, v, cost) -> retourne l'EdgeId
        .def("add_edge", &PerfectMatching::AddEdge, 
             py::arg("i"), py::arg("j"), py::arg("cost"),
             "Ajoute une arête entre les sommets i et j avec un coût associé.")
        
        // Lancer la résolution de l'algorithme
        .def("solve", &PerfectMatching::Solve, 
             "Exécute l'algorithme de couplage parfait de poids minimum.")
        
        // Récupérer le sommet couplé
        .def("get_match", &PerfectMatching::GetMatch, 
             py::arg("i"),
             "Retourne l'identifiant du sommet couplé au sommet i.");
}
