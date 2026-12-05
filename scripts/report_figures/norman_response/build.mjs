import fs from "node:fs/promises";
import path from "node:path";
import { pathToFileURL } from "node:url";

const root = path.resolve(process.env.REPORT_FIGURE_ROOT);
const build = path.join(root, ".build");
await fs.mkdir(build, { recursive: true });
const runtime = process.env.RUNTIME_NODE_MODULES;
const toolsDir = process.env.PRESENTATION_SKILL_TOOLS;
const python = process.env.RUNTIME_PYTHON;
const { Presentation, PresentationFile } = await import(
  pathToFileURL(path.join(runtime, "@oai/artifact-tool/dist/artifact_tool.mjs")).href
);
const { makeSpeakerNotesParagraphs, finalizePresentation } = await import(
  pathToFileURL(path.join(toolsDir, "artifact_tool_utils.mjs")).href
);
const data = JSON.parse(await fs.readFile(path.join(root, "source/figure_data.json"), "utf8"));
const width = 1260;
const height = 452;

if (process.argv[2] === "finalize") {
  const chartSources = Object.fromEntries(data.metrics.map((metric, index) => [
    `ppt/slides/charts/chart${index + 1}.xml`,
    `Norman held-out perturbation response test. ${data.source_csv}, ${metric.key} columns. ` +
    "Mean and sample SD across five matched test splits. X coordinates use the original metric scale.",
  ]));
  const result = await finalizePresentation({
    workspaceDir: root,
    candidatePath: path.join(build, "candidate.pptx"),
    finalPath: path.join(root, "deliverables/Norman response performance.pptx"),
    pythonExecutable: python,
    integrityValidatorPath: path.join(toolsDir, "inspect_presentation_package_integrity.py"),
    layoutValidatorPath: path.join(toolsDir, "inspect_presentation_layout_geometry.py"),
    layoutArgs: ["--expected-slide-size-emu", `${width * 9525},${height * 9525}`, "--validate-bullet-geometry"],
    requestedSlideCount: 1,
    requiredNativeChartOwnerSlides: [1],
    materializeLiteralChartWorkbooks: true,
    chartSources,
    fontPolicy: { basis: "user_request", families: ["Arial"], requestQuote: "Use Arial throughout the figure" },
    verifyArtifactToolImport: true,
    receiptPath: path.join(build, "package-validation.json"),
  });
  console.log(result.finalPath ?? "Finalized editable chart deck");
  process.exit(0);
}

const presentation = Presentation.create({ slideSize: { width, height } });
const slide = presentation.slides.add();
slide.background.fill = "#FFFFFF";
const none = { style: "solid", fill: "none", width: 0 };
const black = "#111111";
const font = "Arial";

function addText(name, value, left, top, boxWidth, boxHeight, pt, alignment, bold = false) {
  const shape = slide.shapes.add({
    name, geometry: "textbox", position: { left, top, width: boxWidth, height: boxHeight },
    fill: "none", line: none,
  });
  shape.text = value;
  shape.text.style = {
    typeface: font, fontSize: `${pt}pt`, alignment, verticalAlignment: "middle",
    autoFit: "none", wrap: "none", insets: 0, bold, color: black,
  };
}

const chartTop = 62;
const chartWidth = 262;
const chartHeight = 355;
const firstChartLeft = 335;
const chartStep = 298;
const coord = value => Number(value.toFixed(data.coordinate_precision_decimal_places));

for (const [index, metric] of data.metrics.entries()) {
  const left = firstChartLeft + chartStep * index;
  addText(`Metric heading ${metric.key}`, metric.title, left, 12, chartWidth, 34, 19, "center");
  const series = metric.estimates.flatMap((row, rowIndex) => {
    const y = metric.estimates.length - rowIndex;
    const lo = coord(row.mean - row.sd);
    const hi = coord(row.mean + row.sd);
    const line = { style: "solid", fill: row.color, width: 2.25 };
    const helper = (name, xValues, values) => ({
      name: `${row.name} ${name}`, xValues, values, marker: { symbol: "none" },
      line, valuesFormatCode: "0.000", xValuesFormatCode: "0.000000000000",
    });
    return [
      helper("SD interval", [lo, hi], [y, y]),
      helper("lower SD cap", [lo, lo], [coord(y - 0.085), coord(y + 0.085)]),
      helper("upper SD cap", [hi, hi], [coord(y - 0.085), coord(y + 0.085)]),
      {
        name: row.name, xValues: [coord(row.mean)], values: [y], line: none,
        marker: { symbol: "circle", size: 4, fill: row.color, line: { ...line, width: 0.5 } },
        valuesFormatCode: "0", xValuesFormatCode: "0.000000000000",
        dataLabelOverrides: [{
          idx: 0, text: row.label, position: "top", fill: "none", line: none,
          showValue: false, showSeriesName: false, showCategoryName: false,
          textStyle: { typeface: font, fontSize: "16pt", bold: row.best, fill: black },
        }],
      },
    ];
  });
  slide.charts.add("scatter", {
    name: metric.title, position: { left, top: chartTop, width: chartWidth, height: chartHeight },
    scatterOptions: { style: "lineWithMarkers", varyColors: false }, series, hasLegend: false,
    chartFill: "#FFFFFF", chartLine: none, plotAreaFill: "#FFFFFF", plotAreaLine: none,
    xAxis: {
      visible: true, position: "bottom", min: metric.min, max: metric.max, majorUnit: metric.major,
      numberFormatCode: metric.tick_format, tickLabelPosition: "low",
      textStyle: { typeface: font, fontSize: "14.5pt", fill: black },
      line: { style: "solid", fill: black, width: 0.85 }, majorGridlines: null, minorGridlines: null,
    },
    yAxis: { visible: false, min: 0.5, max: metric.estimates.length + 0.5, majorGridlines: null, minorGridlines: null, line: none },
  });
}

for (const [index, model] of data.metrics[0].estimates.entries()) {
  const label = model.name.replace("Residual Set", "Residual\nSet");
  const y = 106 + index * 61.1;
  addText(`Model ${model.key}`, label, 30, y - 28, 283, 56, 18, "right");
}
slide.speakerNotes.text = makeSpeakerNotesParagraphs({
  sources: [
    `${data.comparison}.`,
    `${data.source_csv}, validated against the supplied table.`,
    `${data.scope} ${data.interval} ${data.metric_context}`,
  ],
});
await (await PresentationFile.exportPptx(presentation)).save(path.join(build, "draft.pptx"));
const preview = await presentation.export({ slide, format: "png", scale: 1.25 });
await fs.writeFile(path.join(build, "draft.png"), new Uint8Array(await preview.arrayBuffer()));
console.log("Wrote draft with three native scatter charts");
