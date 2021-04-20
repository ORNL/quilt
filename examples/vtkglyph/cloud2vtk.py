from math import radians
import argparse
import csv

import numpy as np
from scipy.spatial.transform import Rotation as R

# ---------------------------------------------------------------------- #
# Read ellipsoid cloud data
# ---------------------------------------------------------------------- #
parser = argparse.ArgumentParser()
parser.add_argument('-i', required=True, help='input cloud file', dest='inputfile')
args = parser.parse_args()
inputfile=args.inputfile
print ("inputfile      is %s" % inputfile)

ellipsoids=[]
with open(inputfile,"r") as p3dfile:
  reader = csv.reader(p3dfile, delimiter=' ', skipinitialspace=True)
  next(reader) # skip first line header
  for row in reader:
    ellipsoids.append([float(i) for i in row])
p3dfile.close()

with open("mygeom.vtk", "w") as vtkfile:
  #----------------------------------------------------------------------
  print("# vtk DataFile Version 2.0\nEllipsoid test\nASCII\nDATASET POLYDATA", file=vtkfile)
  print("POINTS %6d double" % (len(ellipsoids)), file=vtkfile)
  for item in ellipsoids:
    print("% .9e % .9e % .9e" % (item[0], item[1], item[2]), file=vtkfile);
  #----------------------------------------------------------------------
  print("\nPOINT_DATA %6d" % (len(ellipsoids)), file=vtkfile)
  print("TENSORS ellipsoids double", file=vtkfile)
  for item in ellipsoids:
    axis1=np.array([      item[3], 0, 0])
    axis2=np.array([   0, item[4], 0   ])
    axis3=np.array([0, 0, item[5]      ])
    r=R.from_euler('XYZ', [[item[6], item[7], item[8]]])
    axis1=r.apply(axis1)
    axis2=r.apply(axis2)
    axis3=r.apply(axis3)
    print("% .9e % .9e % .9e" % (axis1[0,0], axis1[0,1], axis1[0,2]), file=vtkfile);
    print("% .9e % .9e % .9e" % (axis2[0,0], axis2[0,1], axis2[0,2]), file=vtkfile);
    print("% .9e % .9e % .9e" % (axis3[0,0], axis3[0,1], axis3[0,2]), file=vtkfile);
