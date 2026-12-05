import fs from 'node:fs/promises';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
const O = path.resolve(process.env.REPORT_FIGURE_ROOT);
const B = path.join(O, ".build");
const MOD = process.env.RUNTIME_NODE_MODULES;
const toolsDir = process.env.PRESENTATION_SKILL_TOOLS;
const {FileBlob,PresentationFile}=await import(pathToFileURL(MOD+'/@oai/artifact-tool/dist/artifact_tool.mjs').href);
const {finalizePresentation}=await import(pathToFileURL(toolsDir+'/artifact_tool_utils.mjs').href);
const deliverables = path.join(O, "deliverables");
await fs.mkdir(deliverables, { recursive: true });
const finalPath = path.join(deliverables, "replogle_correlation_report_final.pptx");
const audit = JSON.parse(await fs.readFile(path.join(B, "audit.json"), "utf8"));
const slides = new Map(audit.slides.map(slide => [slide.slide, slide]));
const chartSources = Object.fromEntries(audit.charts.map(chart => {
  const { seed } = slides.get(chart.slide);
  const source = seed ? `similarity_split${seed}.csv` : "similarity_split1.csv through similarity_split5.csv";
  const values = chart.name === "paired-MAE"
    ? "Split MAE and its mean and sample SD"
    : "Measured and predicted cross-cell-line response Pearson correlations";
  return [
    `ppt/slides/charts/chart${chart.index}.xml`,
    `${values} from ${source}, repository commit ${audit.pinnedCommit}.`,
  ];
}));
const result=await finalizePresentation({workspaceDir:O,candidatePath:path.join(B,'candidate.pptx'),finalPath,
 sourcePresentationPath:path.join(B,'raw-native.pptx'),
 pythonExecutable:process.env.RUNTIME_PYTHON,
 integrityValidatorPath:path.join(toolsDir,'inspect_presentation_package_integrity.py'),
 layoutValidatorPath:path.join(toolsDir,'inspect_presentation_layout_geometry.py'),
 layoutArgs:['--expected-slide-size-emu',`${720*9525},${574*9525}`,'--validate-bullet-geometry','--cover-role','preserve'],
 explicitTotalSlideCount:7,requiredNativeChartOwnerSlides:[1,2,3,4,5,6,7],requiredNativeTableOwnerSlides:[],
 materializeLiteralChartWorkbooks:true,chartSources,fontPolicy:{basis:'design',families:['Arial']},
 verifyArtifactToolImport:true,receiptPath:path.join(B,'validation-final.json')});
console.log(JSON.stringify({finalPath,receiptPath:result.receiptPath}));
const p=await PresentationFile.importPptx(await FileBlob.load(finalPath));
for(let i=0;i<p.slides.items.length;i++){
 const png=await p.export({slide:p.slides.items[i],format:'png',scale:2});
 await fs.writeFile(path.join(B,`slide-${i+1}.png`),new Uint8Array(await png.arrayBuffer()));
 console.log('Rendered slide '+(i+1));
}
await fs.copyFile(path.join(B,'slide-1.png'),path.join(deliverables,'replogle_correlation_preview.png'));
