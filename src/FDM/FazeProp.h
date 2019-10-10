#ifndef FAZEPROP_H
#define FAZEPROP_H

#include "GlobalVariables.h"
#include "RunParams.h"
#include "FDM/Yarn.h"

/* ----------------------------------------------------------------------- */
// Phase properties class.
/* ----------------------------------------------------------------------- */
class FazeProp {

  public:
  double anisotropy_strength;
  double mode;
  double symmetry_angle;
  double isotropic_surface_tension;
  double mu_coeff;

  static double mu (void) {
    return param.present ("gibbs_thomson_velocity_coeff") ? 
           param.getfloat("gibbs_thomson_velocity_coeff") : 0.0 ;
  }

  static double Tm (void) {
    return param.present("Tm") ? param.getfloat("Tm") : 0.0;
  }

  static double L (void) { 
    return param.present ("latent_heat") ? 
           param.getfloat("latent_heat") : 1.0; 
  }

  static double kl(void) { 
    return param.present ("liquid_thermal_conductivity") ? 
           param.getfloat("liquid_thermal_conductivity") : 1.0 ;
  }

  static double ks(void) { 
    return param.present ("solid_thermal_conductivity") ?
           param.getfloat("solid_thermal_conductivity") : 1.0 ;
  }

  FazeProp(double gamma, double A_gamma, double m_gamma, double theta_gamma) {
    isotropic_surface_tension = gamma;
    anisotropy_strength = A_gamma;
    mode = m_gamma;
    symmetry_angle = theta_gamma;
    mu_coeff=mu();
  }

  FazeProp(double gamma) {
    isotropic_surface_tension = gamma;
    anisotropy_strength = 0.0;
    mode = 0.0;
    symmetry_angle = 0.0;
    mu_coeff=mu();
  }

  FazeProp(void) {
    isotropic_surface_tension = 0.0;
    anisotropy_strength = 0.0;
    mode = 0.0;
    symmetry_angle = 0.0;
  }

  KOKKOS_INLINE_FUNCTION
  double sigma(double theta) const {
    double p = mode*(theta-symmetry_angle);
    return isotropic_surface_tension *(1.0 - anisotropy_strength*cos(p));
  }

  KOKKOS_INLINE_FUNCTION
  double mu_a(double theta) const {
    double p = mode*(theta-symmetry_angle);
    return mu_coeff *(1.0 - anisotropy_strength*cos(p));
  }
};
/* ----------------------------------------------------------------------- */

#endif
