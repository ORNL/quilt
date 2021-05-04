# trace generated using paraview version 5.9.0
# RSA to run this code from paraview do this: exec(open("script.py").read())

#### import the simple module from the paraview
from paraview.simple import *
#### disable automatic camera reset on 'Show'
paraview.simple._DisableFirstRenderCameraReset()

# create a new 'Legacy VTK Reader'
mygeomvtk = LegacyVTKReader(registrationName='mygeom.vtk', FileNames=['/Users/rsf/CodeWork/quilt/examples/vtkglyph/mygeom.vtk'])

# get active view
renderView1 = GetActiveViewOrCreate('RenderView')

# show data in view
mygeomvtkDisplay = Show(mygeomvtk, renderView1, 'GeometryRepresentation')

# init the 'PiecewiseFunction' selected for 'ScaleTransferFunction'
mygeomvtkDisplay.ScaleTransferFunction.Points = [-0.01124225479, 0.0, 0.5, 0.0, 0.05, 1.0, 0.5, 0.0]

# init the 'PiecewiseFunction' selected for 'OpacityTransferFunction'
mygeomvtkDisplay.OpacityTransferFunction.Points = [-0.01124225479, 0.0, 0.5, 0.0, 0.05, 1.0, 0.5, 0.0]

# hide data in view
Hide(mygeomvtk, renderView1)

# update the view to ensure updated data information
renderView1.Update()

# create a new 'Tensor Glyph'
tensorGlyph1 = TensorGlyph(registrationName='TensorGlyph1', Input=mygeomvtk,
    GlyphType='Sphere')
tensorGlyph1.Tensors = ['POINTS', 'ellipsoids']
tensorGlyph1.Scalars = [None, '1']
tensorGlyph1.ScaleFactor = 1.0

# init the 'Sphere' selected for 'GlyphType'
tensorGlyph1.GlyphType.Center = [0.0, 0.0, 0.0]
tensorGlyph1.GlyphType.Radius = 1.0
tensorGlyph1.GlyphType.ThetaResolution = 32
tensorGlyph1.GlyphType.StartTheta = 0.0
tensorGlyph1.GlyphType.EndTheta = 360.0
tensorGlyph1.GlyphType.PhiResolution = 32
tensorGlyph1.GlyphType.StartPhi = 0.0
tensorGlyph1.GlyphType.EndPhi = 180.0

# Properties modified on tensorGlyph1
tensorGlyph1.Scalars = ['POINTS', '1']

# show data in view
tensorGlyph1Display = Show(tensorGlyph1, renderView1, 'GeometryRepresentation')

# Properties modified on tensorGlyph1
tensorGlyph1.ExtractEigenvalues = 0

# update the view to ensure updated data information
renderView1.Update()

# set active source
SetActiveSource(tensorGlyph1)

### RSA Begin next step for views

