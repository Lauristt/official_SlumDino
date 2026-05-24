import fs from "node:fs/promises";
import path from "node:path";
import { SpreadsheetFile, Workbook } from "@oai/artifact-tool";

function parseArgs(argv) {
  const args = {};
  for (let i = 0; i < argv.length; i += 1) {
    const item = argv[i];
    if (item.startsWith("--")) {
      args[item.slice(2)] = argv[i + 1];
      i += 1;
    }
  }
  return args;
}

function colName(n) {
  let out = "";
  let value = n;
  while (value > 0) {
    const rem = (value - 1) % 26;
    out = String.fromCharCode(65 + rem) + out;
    value = Math.floor((value - 1) / 26);
  }
  return out;
}

function sheetRange(rowCount, colCount) {
  return `A1:${colName(colCount)}${rowCount}`;
}

function normalizeValue(value) {
  if (value === null || value === undefined) return "";
  if (typeof value === "number" && !Number.isFinite(value)) return "";
  return value;
}

function rowsToMatrix(rows, columns) {
  return [
    columns,
    ...rows.map((row) => columns.map((column) => normalizeValue(row[column]))),
  ];
}

function addSheet(workbook, name, rows, columns) {
  const sheet = workbook.worksheets.add(name);
  const matrix = rowsToMatrix(rows, columns);
  sheet.getRange(sheetRange(matrix.length, columns.length)).values = matrix;
  return sheet;
}

const args = parseArgs(process.argv.slice(2));
if (!args["data-json"] || !args["output-xlsx"]) {
  throw new Error("Usage: node build_hard_negative_annotation_workbook.mjs --data-json DATA.json --output-xlsx OUT.xlsx");
}

const dataPath = path.resolve(args["data-json"]);
const outputPath = path.resolve(args["output-xlsx"]);
const data = JSON.parse(await fs.readFile(dataPath, "utf8"));

const workbook = Workbook.create();

const instructions = [
  ["Hard-Negative Annotation Workbook", ""],
  ["How to label", "Only manually label non-slum rows where needs_hard_negative_label = yes."],
  ["Allowed classes", "non_urban / built_up_other / dense_formal / unclear"],
  ["Auto labels", "Black or strong black-side images are already marked unclear and keep_for_hard_negative = no."],
  ["Important", "If uncertain, use unclear. The hard-negative experiment should prefer clean labels over large noisy labels."],
  ["non_urban", "非城市/非建成区：水体、绿地、农田、裸地、空地，建筑/道路纹理很少。"],
  ["built_up_other", "建成区但不是 slum，也不是最难的 dense formal：低密住宅、工业、道路/铁路/港区、商业设施、混合建成区。"],
  ["dense_formal", "密集但规则/正式的建成区：规则楼栋、公寓/正式住宅区、工业/商业建筑群；视觉密度接近 slum 但形态更规则。"],
  ["unclear", "无法判断、全黑/黑边、阴影严重、混合严重、疑似漏标、类别拿不准。"],
  ["class_code note", "0=non_urban, 1=built_up_other, 2=dense_formal, 3=unclear, 4=slum_existing_label."],
];
addSheet(workbook, "Instructions", instructions.map(([item, value]) => ({ item, value })), ["item", "value"]);

addSheet(workbook, "Summary", data.summary, ["item", "value"]);

addSheet(workbook, "Class_Definitions", data.class_definitions, [
  "class_code",
  "classification",
  "中文解释",
  "hard_negative_role",
  "标注建议",
]);

const labelColumns = [
  "label_id",
  "tile_code",
  "stem",
  "dataset_part",
  "slum_coverage",
  "needs_hard_negative_label",
  "classification",
  "keep_for_hard_negative",
  "auto_flag",
  "black_fraction",
  "max_side_black_fraction",
  "blackest_side",
  "numbered_image_path",
  "numbered_mask_path",
  "original_image_path",
  "original_mask_path",
  "notes",
];
addSheet(workbook, "To_Label_NonSlum", data.to_label, labelColumns);

const allColumns = [
  "label_id",
  "tile_code",
  "stem",
  "dataset_part",
  "slum_coverage",
  "existing_binary_label",
  "needs_hard_negative_label",
  "classification",
  "keep_for_hard_negative",
  "auto_flag",
  "black_fraction",
  "max_side_black_fraction",
  "blackest_side",
  "mask_positive_fraction",
  "numbered_image_path",
  "numbered_mask_path",
  "original_image_path",
  "original_mask_path",
  "notes",
];
addSheet(workbook, "All_Tiles_Mapping", data.all_tiles, allColumns);

const check = await workbook.inspect({
  kind: "table",
  range: "To_Label_NonSlum!A1:Q8",
  include: "values",
});
console.log(check.ndjson);

const errors = await workbook.inspect({
  kind: "match",
  searchTerm: "#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A",
  options: { useRegex: true, maxResults: 50 },
  summary: "formula error scan",
});
console.log(errors.ndjson);

await fs.mkdir(path.dirname(outputPath), { recursive: true });
const output = await SpreadsheetFile.exportXlsx(workbook);
await output.save(outputPath);
console.log(`Saved ${outputPath}`);
