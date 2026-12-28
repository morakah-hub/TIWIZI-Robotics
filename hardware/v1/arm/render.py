"""Off-screen shaded views (VTK)."""
import sys, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT), str(ROOT/"arm")]
import vtk, cadquery as cq
def actor(w, rgb, op=1.0, edges=True):
    sh = cq.Compound.makeCompound(w.solids().vals()); v, t = sh.tessellate(0.2, 0.25)
    P = vtk.vtkPoints(); [P.InsertNextPoint(*p.toTuple()) for p in v]; CA = vtk.vtkCellArray()
    for f in t: CA.InsertNextCell(3); [CA.InsertCellPoint(i) for i in f]
    d = vtk.vtkPolyData(); d.SetPoints(P); d.SetPolys(CA); n = vtk.vtkPolyDataNormals(); n.SetInputData(d); n.SetFeatureAngle(30); n.SplittingOn(); n.ConsistencyOn()
    c = vtk.vtkCleanPolyData(); c.SetInputData(d); e = vtk.vtkFeatureEdges(); e.SetInputConnection(c.GetOutputPort()); e.SetFeatureAngle(30); e.BoundaryEdgesOff(); e.NonManifoldEdgesOff(); e.ColoringOff(); out = []
    for src, col in ((n, rgb), (e, (.12, .16, .2)))[:2 if edges else 1]:
        m = vtk.vtkPolyDataMapper(); m.SetInputConnection(src.GetOutputPort()); m.ScalarVisibilityOff(); a = vtk.vtkActor(); a.SetMapper(m); p = a.GetProperty(); p.SetColor(*col); p.SetOpacity(op)
        if col is rgb: p.SetAmbient(.35); p.SetDiffuse(.7)
        else: p.SetLineWidth(1.4)
        out.append(a)
    return out
def render(items, path, cam, size=(1600, 1100), parallel=None, pts=()):
    r = vtk.vtkRenderer(); r.SetBackground(1, 1, 1)
    for it in items: [r.AddActor(a) for a in actor(*it)]
    k = vtk.vtkLightKit(); k.AddLightsToRenderer(r); c = r.GetActiveCamera(); c.SetPosition(*cam[0]); c.SetFocalPoint(*cam[1]); c.SetViewUp(*(cam[3] if len(cam) > 3 else (0, 0, 1))); c.SetViewAngle(cam[2])
    if parallel: c.ParallelProjectionOn(); c.SetParallelScale(parallel)
    r.ResetCameraClippingRange(); W = vtk.vtkRenderWindow(); W.SetOffScreenRendering(1); W.SetMultiSamples(8); W.SetSize(*size); W.AddRenderer(r); W.Render()
    f = vtk.vtkWindowToImageFilter(); f.SetInput(W); f.ReadFrontBufferOff(); f.Update(); o = vtk.vtkPNGWriter(); o.SetFileName(str(path)); o.SetInputConnection(f.GetOutputPort()); o.Write()
    out = []                                                  # picture coordinates (pixels from top left) of 3D points, for labels
    for p in pts: r.SetWorldPoint(*p, 1); r.WorldToDisplay(); d = r.GetDisplayPoint(); out.append((d[0], size[1]-d[1]))
    return out
