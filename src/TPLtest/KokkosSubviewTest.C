#include <Kokkos_Core.hpp>

int main (int argc, char* argv[]) {
  Kokkos::initialize (argc, argv);

  Kokkos::View<double [120][140][96]> f1;
  Kokkos::View<double ***, Kokkos::LayoutStride> f2;

  f2=Kokkos::subview(f1, Kokkos::ALL(), Kokkos::ALL(), Kokkos::ALL());

  Kokkos::finalize ();
}

