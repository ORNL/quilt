#ifndef ASSIGNBC_H
#define ASSIGNBC_H

#include "FDM/BCClass.h"

#include "init/dirichlet.h"
#include "init/neumann.h"
#include "init/StreamFunction.h"
#include "init/PotentialFunction.h"

template<int NX, int NY, int NZ>
class AssignBC {
  private:
    typedef BC<NX,NY,NZ> BC_T;
  public:
    static void assign_bc_type(BC_T* &bc_ptr, std::string bc_type) {
      if(bc_type=="dirichlet")
        bc_ptr = new dirichlet<NX,NY,NZ>();
      else if(bc_type=="neumann")
        bc_ptr = new neumann<NX,NY,NZ>();
      else if(bc_type=="StreamFunction")
        bc_ptr = new streamfunction<NX,NY,NZ>();
      else if(bc_type=="PotentialFunction")
        bc_ptr = new potentialfunction<NX,NY,NZ>();
      else {
        printf("Invalid BC %s\n", bc_type.c_str());
        exit(EXIT_FAILURE);
      }
    }
};
#endif
