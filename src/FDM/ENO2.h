#ifndef ENO2_H
#define ENO2_H

#include "FDM/Tulle.h"
#include "FDM/Inego.h"

#if defined(__CUDACC__) || defined(__HIPCC__)
  #include <thrust/tuple.h>
  namespace TUP=thrust;
#else
  #include <tuple>
  namespace TUP=std;
#endif

// 2nd order ENO+ and ENO- operators

template<int NX, int NY, int NZ>
class ENO2M {
  public:
    static const int NH=2;

  private:
    typedef typename Yarn::StridedScalarFieldType         Field1DVarType;
    typedef typename Tulle<NX,NY,NZ>::StridedFieldVarType StridedFieldVarType;
    KOKKOS_FUNCTION
    static double minmod_limiter(const double x, const double y){
      if(x*y<0.0) return 0.0;
      if(std::fabs(x)>std::fabs(y)) return y;
      return x;
    }

  public: 
    struct dfdx{
      static_assert(NX==1 || NX>3, "ENO2 requires 3+ points");
      StridedFieldVarType f; 
      Field1DVarType df; 
      double scale; 
      dfdx(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {}; 
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,NH,0,0>(n);
        double Dm  = ( - 1.0* f(i-1,j  ,k  )
                       + 1.0* f(i  ,j  ,k  ) ) *scale       ;
        double Dmm = ( + 1.0* f(i-2,j  ,k  )
                       - 2.0* f(i-1,j  ,k  )
                       + 1.0* f(i  ,j  ,k  ) ) *scale*scale ;
        double Dpm = ( + 1.0* f(i-1,j  ,k  )
                       - 2.0* f(i  ,j  ,k  )
                       + 1.0* f(i+1,j  ,k  ) ) *scale*scale ;
        df(l) = Dm + 0.5*minmod_limiter(Dmm,Dpm)/scale;
      }
    };

    struct dfdy{
      static_assert(NY==1 || NY>3, "ENO2 requires 3+ points");
      StridedFieldVarType f; 
      Field1DVarType df; 
      double scale; 
      dfdy(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {}; 
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,0,NH,0>(n);
        double Dm  = ( - 1.0* f(i  ,j-1,k  )
                       + 1.0* f(i  ,j  ,k  ) ) *scale       ;
        double Dmm = ( + 1.0* f(i  ,j-2,k  )
                       - 2.0* f(i  ,j-1,k  )
                       + 1.0* f(i  ,j  ,k  ) ) *scale*scale ;
        double Dpm = ( + 1.0* f(i  ,j-1,k  )
                       - 2.0* f(i  ,j  ,k  )
                       + 1.0* f(i  ,j+1,k  ) ) *scale*scale ;
        df(l) = Dm + 0.5*minmod_limiter(Dmm,Dpm)/scale;
      }
    };

    struct dfdz{
      static_assert(NZ==1 || NZ>3, "ENO2 requires 3+ points");
      StridedFieldVarType f; 
      Field1DVarType df; 
      double scale; 
      dfdz(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {}; 
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,0,0,NH>(n);
        double Dm  = ( - 1.0* f(i  ,j  ,k-1)
                       + 1.0* f(i  ,j  ,k  ) ) *scale       ;
        double Dmm = ( + 1.0* f(i  ,j  ,k-2)
                       - 2.0* f(i  ,j  ,k-1)
                       + 1.0* f(i  ,j  ,k  ) ) *scale*scale ;
        double Dpm = ( + 1.0* f(i  ,j  ,k-1)
                       - 2.0* f(i  ,j  ,k  )
                       + 1.0* f(i  ,j  ,k+1) ) *scale*scale ;
        df(l) = Dm + 0.5*minmod_limiter(Dmm,Dpm)/scale;
      }
    };

    struct dfdx_left_boundary{
      StridedFieldVarType f;
      Field1DVarType df;
      double scale;
      dfdx_left_boundary(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {};
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,NH,0,0>(n);
        double Dm  = ( - 1.0* f(i-1,j  ,k  )
                       + 1.0* f(i  ,j  ,k  ) ) *scale       ;
        double Dpm = ( + 1.0* f(i-1,j  ,k  )
                       - 2.0* f(i  ,j  ,k  )
                       + 1.0* f(i+1,j  ,k  ) ) *scale*scale ;
        if (i==NH+0)    df(l) = 0.0 ;
        if (i==NH+1)    df(l) = Dm  ;
      }
    };

    struct dfdx_right_boundary{
      StridedFieldVarType f;
      Field1DVarType df;
      double scale;
      dfdx_right_boundary(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {};
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,NH,0,0>(n);
        double Dm  = ( - 1.0* f(i-1,j  ,k  )
                       + 1.0* f(i  ,j  ,k  ) ) *scale       ;
        double Dmm = ( + 1.0* f(i-2,j  ,k  )
                       - 2.0* f(i-1,j  ,k  )
                       + 1.0* f(i  ,j  ,k  ) ) *scale*scale ;
        if (i==NH+NX-1) df(l) = Dm ;
      }                  
    };                   

    struct dfdy_left_boundary{
      StridedFieldVarType f;
      Field1DVarType df;
      double scale;
      dfdy_left_boundary(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {};
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,0,NH,0>(n);
        double Dm  = ( - 1.0* f(i  ,j-1,k  )
                       + 1.0* f(i  ,j  ,k  ) ) *scale       ;
        double Dpm = ( + 1.0* f(i  ,j-1,k  )
                       - 2.0* f(i  ,j  ,k  )
                       + 1.0* f(i  ,j+1,k  ) ) *scale*scale ;
        if (j==NH+0)    df(l) = 0.0 ;
        if (j==NH+1)    df(l) = Dm  ;
      }
    };

    struct dfdy_right_boundary{
      StridedFieldVarType f;
      Field1DVarType df;
      double scale;
      dfdy_right_boundary(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {};
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,0,NH,0>(n);
        double Dm  = ( - 1.0* f(i  ,j-1,k  )
                       + 1.0* f(i  ,j  ,k  ) ) *scale       ;
        double Dmm = ( + 1.0* f(i  ,j-2,k  )
                       - 2.0* f(i  ,j-1,k  )
                       + 1.0* f(i  ,j  ,k  ) ) *scale*scale ;
        if (j==NH+NY-1) df(l) = Dm ;
      }
    };

    struct dfdz_left_boundary{
      StridedFieldVarType f;
      Field1DVarType df;
      double scale;
      dfdz_left_boundary(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {};
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,0,0,NH>(n);
        double Dm  = ( - 1.0* f(i  ,j  ,k-1)
                       + 1.0* f(i  ,j  ,k  ) ) *scale       ;
        double Dpm = ( + 1.0* f(i  ,j  ,k-1)
                       - 2.0* f(i  ,j  ,k  )
                       + 1.0* f(i  ,j  ,k+1) ) *scale*scale ;
        if(k==NH+0)     df(l) = 0.0 ;
        if(k==NH+1)     df(l) = Dm  ;

      }
    };

    struct dfdz_right_boundary{
      StridedFieldVarType f;
      Field1DVarType df;
      double scale;
      dfdz_right_boundary(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {};
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,0,0,NH>(n);
        double Dm  = ( - 1.0* f(i  ,j  ,k-1)
                       + 1.0* f(i  ,j  ,k  ) ) *scale       ;
        double Dmm = ( + 1.0* f(i  ,j  ,k-2)
                       - 2.0* f(i  ,j  ,k-1)
                       + 1.0* f(i  ,j  ,k  ) ) *scale*scale ;
        if (k==NH+NZ-1) df(l) = Dm  ;
      }
    };
};

template<int NX, int NY, int NZ>
class ENO2P {
  public:
    static const int NH=2;

  private:
    typedef typename Yarn::StridedScalarFieldType         Field1DVarType;
    typedef typename Tulle<NX,NY,NZ>::StridedFieldVarType StridedFieldVarType;
    KOKKOS_FUNCTION
    static double minmod_limiter(const double x, const double y){
      if(x*y<0.0) return 0.0;
      if(std::fabs(x)>std::fabs(y)) return y;
      return x;
    }

  public: 
    struct dfdx{
      static_assert(NX==1 || NX>3, "ENO2 requires 3+ points");
      StridedFieldVarType f; 
      Field1DVarType df; 
      double scale; 
      dfdx(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {}; 
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,NH,0,0>(n);
        double Dm  = ( + 1.0* f(i+1,j  ,k  )
                       - 1.0* f(i  ,j  ,k  ) ) *scale       ;
        double Dmm = ( + 1.0* f(i+2,j  ,k  )
                       - 2.0* f(i+1,j  ,k  )
                       + 1.0* f(i  ,j  ,k  ) ) *scale*scale ;
        double Dpm = ( + 1.0* f(i+1,j  ,k  )
                       - 2.0* f(i  ,j  ,k  )
                       + 1.0* f(i-1,j  ,k  ) ) *scale*scale ;
        df(l) = Dm - 0.5*minmod_limiter(Dmm,Dpm)/scale;
      }
    };

    struct dfdy{
      static_assert(NY==1 || NY>3, "ENO2 requires 3+ points");
      StridedFieldVarType f; 
      Field1DVarType df; 
      double scale; 
      dfdy(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {}; 
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,0,NH,0>(n);
        double Dm  = ( + 1.0* f(i  ,j+1,k  )
                       - 1.0* f(i  ,j  ,k  ) ) *scale       ;
        double Dmm = ( + 1.0* f(i  ,j+2,k  )
                       - 2.0* f(i  ,j+1,k  )
                       + 1.0* f(i  ,j  ,k  ) ) *scale*scale ;
        double Dpm = ( + 1.0* f(i  ,j+1,k  )
                       - 2.0* f(i  ,j  ,k  )
                       + 1.0* f(i  ,j-1,k  ) ) *scale*scale ;
        df(l) = Dm - 0.5*minmod_limiter(Dmm,Dpm)/scale;
      }
    };

    struct dfdz{
      static_assert(NZ==1 || NZ>3, "ENO2 requires 3+ points");
      StridedFieldVarType f; 
      Field1DVarType df; 
      double scale; 
      dfdz(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {}; 
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,0,0,NH>(n);
        double Dm  = ( + 1.0* f(i  ,j  ,k+1)
                       - 1.0* f(i  ,j  ,k  ) ) *scale       ;
        double Dmm = ( + 1.0* f(i  ,j  ,k+2)
                       - 2.0* f(i  ,j  ,k+1)
                       + 1.0* f(i  ,j  ,k  ) ) *scale*scale ;
        double Dpm = ( + 1.0* f(i  ,j  ,k+1)
                       - 2.0* f(i  ,j  ,k  )
                       + 1.0* f(i  ,j  ,k-1) ) *scale*scale ;
        df(l) = Dm - 0.5*minmod_limiter(Dmm,Dpm)/scale;
      }
    };

    struct dfdx_right_boundary{
      StridedFieldVarType f;
      Field1DVarType df;
      double scale;
      dfdx_right_boundary(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {};
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,NH,0,0>(n);
        double Dm  = ( + 1.0* f(i+1,j  ,k  )
                       - 1.0* f(i  ,j  ,k  ) ) *scale       ;
        double Dpm = ( + 1.0* f(i+1,j  ,k  )
                       - 2.0* f(i  ,j  ,k  )
                       + 1.0* f(i-1,j  ,k  ) ) *scale*scale ;
        if (i==NH+NX-1) df(l) = 0.0 ;
        if (i==NH+NX-2) df(l) = Dm  ;
      }
    };

    struct dfdx_left_boundary{
      StridedFieldVarType f;
      Field1DVarType df;
      double scale;
      dfdx_left_boundary(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {};
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,NH,0,0>(n);
        double Dm  = ( + 1.0* f(i+1,j  ,k  )
                       - 1.0* f(i  ,j  ,k  ) ) *scale       ;
        double Dmm = ( + 1.0* f(i+2,j  ,k  )
                       - 2.0* f(i+1,j  ,k  )
                       + 1.0* f(i  ,j  ,k  ) ) *scale*scale ;
        if (i==NH+0)    df(l) = Dm  ;
      }                  
    };                   

    struct dfdy_right_boundary{
      StridedFieldVarType f;
      Field1DVarType df;
      double scale;
      dfdy_right_boundary(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {};
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,0,NH,0>(n);
        double Dm  = ( + 1.0* f(i  ,j+1,k  )
                       - 1.0* f(i  ,j  ,k  ) ) *scale       ;
        double Dpm = ( + 1.0* f(i  ,j+1,k  )
                       - 2.0* f(i  ,j  ,k  )
                       + 1.0* f(i  ,j-1,k  ) ) *scale*scale ;
        if (j==NH+NY-1) df(l) = 0.0 ;
        if (j==NH+NY-2) df(l) = Dm  ;
      }
    };

    struct dfdy_left_boundary{
      StridedFieldVarType f;
      Field1DVarType df;
      double scale;
      dfdy_left_boundary(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {};
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,0,NH,0>(n);
        double Dm  = ( + 1.0* f(i  ,j+1,k  )
                       - 1.0* f(i  ,j  ,k  ) ) *scale       ;
        double Dmm = ( + 1.0* f(i  ,j+2,k  )
                       - 2.0* f(i  ,j+1,k  )
                       + 1.0* f(i  ,j  ,k  ) ) *scale*scale ;
        if (j==NH+0)    df(l) = Dm  ;
      }
    };

    struct dfdz_right_boundary{
      StridedFieldVarType f;
      Field1DVarType df;
      double scale;
      dfdz_right_boundary(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {};
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,0,0,NH>(n);
        double Dm  = ( + 1.0* f(i  ,j  ,k+1)
                       - 1.0* f(i  ,j  ,k  ) ) *scale       ;
        double Dpm = ( + 1.0* f(i  ,j  ,k+1)
                       - 2.0* f(i  ,j  ,k  )
                       + 1.0* f(i  ,j  ,k-1) ) *scale*scale ;
        if (k==NH+NZ-1) df(l) = 0.0 ;
        if (k==NH+NZ-2) df(l) = Dm  ;

      }
    };

    struct dfdz_left_boundary{
      StridedFieldVarType f;
      Field1DVarType df;
      double scale;
      dfdz_left_boundary(StridedFieldVarType f_, Field1DVarType df_, double scale_): f(f_), df(df_), scale(scale_) {};
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_t n) const {
        size_t l=n;
        int      i,j,k;
        TUP::tie(i,j,k) = Inego<NX,NY,NZ,0,0,NH>(n);
        double Dm  = ( + 1.0* f(i  ,j  ,k+1)
                       - 1.0* f(i  ,j  ,k  ) ) *scale       ;
        double Dmm = ( + 1.0* f(i  ,j  ,k+2)
                       - 2.0* f(i  ,j  ,k+1)
                       + 1.0* f(i  ,j  ,k  ) ) *scale*scale ;
        if (k==NH+0)   df(l) = Dm   ;
      }
    };
};

#endif
