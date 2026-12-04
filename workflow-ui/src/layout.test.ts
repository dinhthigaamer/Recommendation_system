import { layout } from "./layout";

test("layout orders a chain left to right and survives a loop edge", () => {
  const nodes = ["S3", "S4", "S7"].map(id => ({ id, width: 160, height: 48 }));
  const pos = layout(nodes, [{ from: "S3", to: "S4" }, { from: "S4", to: "S7" }, { from: "S7", to: "S3" }], "LR");
  expect(Object.keys(pos).sort()).toEqual(["S3", "S4", "S7"]);
  expect(pos.S3.x).toBeLessThan(pos.S4.x);
  expect(pos.S4.x).toBeLessThan(pos.S7.x);
});
