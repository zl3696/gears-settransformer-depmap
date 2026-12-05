import path from "node:path";
import { execFileSync } from "node:child_process";
import { pathToFileURL } from "node:url";

const root = path.resolve(process.env.REPORT_FIGURE_ROOT);
const build = path.join(root, ".build");
const toolsDir = process.env.PRESENTATION_SKILL_TOOLS;
const python = process.env.RUNTIME_PYTHON;
const { finalizePresentation } = await import(
  pathToFileURL(path.join(toolsDir, "artifact_tool_utils.mjs")).href
);
const candidate = path.join(build, "candidate_3sigfig.pptx");
const charts = execFileSync(python, ["-c",
  "import re, sys, zipfile; print(*[k for k in zipfile.ZipFile(sys.argv[1]).namelist() if re.fullmatch(r'ppt/(?:slides/)?charts/chart[0-9]+[.]xml', k)], sep=chr(10))",
  candidate], { encoding: "utf8" }).trim().split("\n");
if (charts.length !== 10) throw new Error("Expected ten native charts.");
const result = await finalizePresentation({
  workspaceDir: root,
  candidatePath: candidate,
  finalPath: path.join(root, "deliverables/replogle_transfer_performance_with_depmap_ridge_3sigfig.pptx"),
  sourcePresentationPath: path.join(build, "before_3sigfig.pptx"),
  pythonExecutable: python,
  integrityValidatorPath: path.join(toolsDir, "inspect_presentation_package_integrity.py"),
  layoutValidatorPath: path.join(toolsDir, "inspect_presentation_layout_geometry.py"),
  layoutArgs: ["--expected-slide-size-emu", "17145000,8763000", "--validate-bullet-geometry", "--cover-role", "preserve"],
  requestedSlideCount: 1,
  requiredNativeChartOwnerSlides: [1],
  requiredEmbeddedWorkbookChartOwnerSlides: [1],
  fontPolicy: {
    basis: "user_request", families: ["Arial"],
    requestQuote: "Use Arial throughout the figure, including axes, value labels, model names, panel titles, and embedded worksheet cells.",
  },
  verifyArtifactToolImport: true,
  receiptPath: path.join(build, "validation_3sigfig.json"),
});
console.log(JSON.stringify(result));
