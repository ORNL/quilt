#ifndef WTFCN
#define WTFCN

KOKKOS_FUNCTION
double wtfcn(double a, double b) {
  //return tanh(a/0.000033)*(1.0-tanh(b));
  return exp(-(a-1.0)*(a-1.0)/2.0/0.05)*(1.0-tanh(b));
}

#endif
