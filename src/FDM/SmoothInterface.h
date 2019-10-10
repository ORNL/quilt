#ifndef SMOOTH_H
#define SMOOTH_H 
// ---------------------------------------------------------------- //
// Heaviside and delta functions
// ---------------------------------------------------------------- //
#define intrfc_thk 3

KOKKOS_INLINE_FUNCTION
static double He(double f, double delx) {
  double ei=(double) intrfc_thk*delx;
  const double pi=4.0*atan(1.0);
  if(f<-ei) return 0.0;
  if(f> ei) return 1.0;
  return 0.5*(1.0+f/ei+(1/pi)*sin(pi*f/ei));
}

KOKKOS_INLINE_FUNCTION
static double delta(double f, double delx) {
  double ei=(double) intrfc_thk*delx;
  const double pi=4.0*atan(1.0);
  if(std::fabs(f)<=ei) return (1.0+cos(pi*f/ei))/2.0/ei;
  return 0.0;
}

#endif

