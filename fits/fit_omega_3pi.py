import ROOT as R
import os
import glob
import argparse
import tempfile

R.RooMsgService.instance().setGlobalKillBelow(R.RooFit.ERROR)
R.RooMsgService.instance().setSilentMode(R.kTRUE)

# Create an ArgumentParser object
parser = argparse.ArgumentParser(description="Test with arguments")

parser.add_argument("-tt", "--track_type", help="Specify the track type", default="DDL") 

args = parser.parse_args()
track = args.track_type
print(track)


# data = R.TChain("ch_data")
# directory_path = f"00229334_00000004_1.hyperons.root/TupleOmegac2OmegaPiPiPi_{track}/DecayTree" 
# data.Add(directory_path)  # Replace {tree} with your actual tree name
# print(data.GetEntries())

#------------------filter ------------------------------------
# Original TreePfad
vars_needed = ["Omega_M"]
treename = f"TupleOmegac2OmegaPiPiPi_{track}/DecayTree"
filename = "00229334_00000004_1.hyperons.root"

df = R.ROOT.RDataFrame(treename, filename)

if track == "DDD":
    df = df.Filter("K_PT > 200 && K_PIDK > 5 && K_ProbNNk > 0.1")

# Nur die benötigte Spalte lesen
temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".root")
snapshot_file = temp_file.name
temp_file.close()

df.Snapshot(treename, snapshot_file, vars_needed)

# Jetzt kleine Datei mit TChain laden
data = R.TChain(treename)
data.Add(snapshot_file)
print(data.GetEntries())  

#-----------------------------------------------------------


mass = 1670

x_range = R.RooRealVar("Omega_M", "Omega mass", mass-30, mass+30)
RDS_data = R.RooDataSet("data", "data", data, R.RooArgSet(x_range))

entries_data = RDS_data.sumEntries()
#x_plot_range = R.RooRealVar("Omegac_M_plot", "Omegac mass (for plotting)", 2600, 2800)

mean = R.RooRealVar("#mu", "mean", mass, 1650, 1690)
sigma = R.RooRealVar("#sigma", "sigma", 5, 0.1, 30)

Gaussian = R.RooGaussian('Gaussian', 'Gaussian', x_range, mean, sigma)

# Define the coefficients
c1 = R.RooRealVar("c1", "Constant term", 0, -1, +1)  

# Create Chebyshev polynomial for the background
Chebychev = R.RooChebychev("bkg_model", "Background Model", x_range, R.RooArgList(c1))

#Defines the expected number of signal/background events
sig_yield = R.RooRealVar("N_{sig}", "Signal yield", entries_data*0.2, 0, 1.2*entries_data)
bkg_yield = R.RooRealVar("N_{bkg}", "Background yield", entries_data*0.8, 0, 1.2*entries_data)
model = R.RooAddPdf("model", "model", R.RooArgList(Gaussian, Chebychev), R.RooArgList(sig_yield, bkg_yield))

results = model.fitTo(RDS_data, R.RooFit.Save(True))
results.Print()

# Create a frame for plotting using the plotting range
nBin=50
xframe = x_range.frame(R.RooFit.Title(f"Fit Result {track}"), Bins=nBin)

# Ensure RDS_data is using x_fit_range for plotting
R.gStyle.SetTextSize(0.08) 

RDS_data.plotOn(xframe, R.RooFit.Name("Data"))  # Plot the data points
model.plotOn(xframe, R.RooFit.LineColor(R.kRed), R.RooFit.Name("PDF"))  # Plot the fit model
model.plotOn(xframe, R.RooFit.Components("Gaussian"), R.RooFit.LineColor(R.kBlue), R.RooFit.LineStyle(R.kDashed), R.RooFit.Name("Signal"))
# Plot the Chebychev with proper scaling
model.plotOn(xframe, R.RooFit.Components("bkg_model"), R.RooFit.LineColor(R.kOrange), R.RooFit.LineStyle(R.kDashed), R.RooFit.Name("Background"))
#model.paramOn(xframe, R.RooFit.Layout(0.72, 0.82, 0.5))

xframe.GetXaxis().SetTitle("#it{m}(" + '#Omega^{-} )'+"[MeV/#it{c}^{2}]")
bin_width = (x_range.getMax() - x_range.getMin()) / nBin
#xframe.GetYaxis().SetTitle(f"Candidates/({bin_width}MeV/#itc^{2})")
xframe.GetYaxis().SetTitle(f"Candidates/({bin_width:.2f} MeV/#it{{c}}^{{2}})")
# Create a canvas
c = R.TCanvas("fit_canvas", "Fit Results", 1600, 1000)
xframe.Draw()  # Draw the frame on the canvas

# Create a legend in the upper left corner
legend = R.TLegend(0.2, 0.68, 0.40, 0.86) # Specify the position of the legend (x1, y1, x2, y2)
legend.SetTextSize(0.04) 
legend.AddEntry("Data", "Data", "p")  # Add data legend entry
legend.AddEntry("PDF", "Total Fit", "l")  # Add total fit legend entry
legend.AddEntry("Signal", "Signal Fit", "l")  # Add signal legend entry
legend.AddEntry("Background", "Background Fit", "l")  # Add signal legend entry
legend.Draw()  # Draw the legend on the canvas

# Save the canvas to a file
c.SaveAs(f"Plots_o_3pi/fit_results_Omega_{track}_final.png")  # Save as a PNG file
