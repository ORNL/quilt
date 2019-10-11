#include <Kokkos_Core.hpp>

int main (int argc, char* argv[]) {
  Kokkos::initialize (argc, argv);
  const int n = 10;
  const int nm1=n-1;
  int sum = 0;
  Kokkos::parallel_reduce (n, KOKKOS_LAMBDA (const int i, int& lsum) {
      lsum += i*i;
    }, sum);
  printf ("Sum of squares of integers from 0 to %i is %i\n", n-1, sum);

  Kokkos::finalize ();
  return (sum == nm1*n*(nm1+n)/6) ? 0 : 1;
}

