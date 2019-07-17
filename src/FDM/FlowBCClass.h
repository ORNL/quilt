#ifndef FLOWBC_H
#define FLOWBC_H

#include "FDM/Tulle.h"

template<int NX, int NY, int NZ>
class FlowBC {
    private:
    typedef          Tulle<NX,NY,NZ> TulleIntrr;
    typedef typename TulleIntrr::StridedFieldVarType StridedFieldVarType; 

    public :
    virtual void x_lft(StridedFieldVarType U, StridedFieldVarType V, StridedFieldVarType W, StridedFieldVarType P) { } ;
    virtual void x_rgt(StridedFieldVarType U, StridedFieldVarType V, StridedFieldVarType W, StridedFieldVarType P) { } ;
    virtual void y_lft(StridedFieldVarType U, StridedFieldVarType V, StridedFieldVarType W, StridedFieldVarType P) { } ;
    virtual void y_rgt(StridedFieldVarType U, StridedFieldVarType V, StridedFieldVarType W, StridedFieldVarType P) { } ;
    virtual void z_lft(StridedFieldVarType U, StridedFieldVarType V, StridedFieldVarType W, StridedFieldVarType P) { } ;
    virtual void z_rgt(StridedFieldVarType U, StridedFieldVarType V, StridedFieldVarType W, StridedFieldVarType P) { } ;
};
#endif
