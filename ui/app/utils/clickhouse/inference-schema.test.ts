// Modified by Delta-AI under Apache 2.0
import { expect, test } from "vitest";
import { InferenceFilterSchema } from "~/components/querybuilder/inference-filter-schema";
import { FeedbackRequestSchema } from "../tensorzero/tensorzero";
import {
  chatInferenceRowSchema,
  jsonInferenceRowSchema,
  toolSchema,
} from "./inference";

test("inference rows keep legacy UUID shapes and default tags", () => {
  const row = {
    id: "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee",
    episode_id: "01942e26-618b-7b80-b492-34bed9f6d872",
    function_name: "example",
    variant_name: "baseline",
    input: "{}",
    output: "{}",
    inference_params: "{}",
    processing_time_ms: 42,
    timestamp: "2026-01-01T00:00:00Z",
    extra_body: null,
  };
  expect(
    chatInferenceRowSchema.parse({ ...row, tool_params: "{}" }).tags,
  ).toEqual({});
  const jsonRow = { ...row, output_schema: "{}" };
  expect(jsonInferenceRowSchema.parse(jsonRow).id).toBe(row.id);
  expect(
    jsonInferenceRowSchema.safeParse({ ...jsonRow, id: "invalid" }).success,
  ).toBe(false);
});

test("old tool rows preserve nested parameters and normalize the tool type", () => {
  const tool = {
    name: "lookup",
    description: "Lookup",
    strict: true,
    parameters: { keys: ["a", 2, null], nested: { flag: true } },
  };
  const expected = { ...tool, type: "function" };
  expect(toolSchema.parse(tool)).toEqual(expected);
  expect(toolSchema.parse({ ...tool, type: "client_side_function" })).toEqual(
    expected,
  );
});

test("feedback accepts JSON values and requires string tag values", () => {
  const feedback = {
    episode_id: null,
    inference_id: "test",
    metric_name: "result",
    tags: { team: "test" },
    value: { items: [true, { ok: null }] },
  };
  expect(FeedbackRequestSchema.parse(feedback)).toEqual(feedback);
  expect(
    FeedbackRequestSchema.safeParse({ ...feedback, tags: { team: 1 } }).success,
  ).toBe(false);
});

test("nested query filters validate tag keys at every level", () => {
  const tag = {
    type: "tag",
    key: "name",
    value: "test",
    comparison_operator: "=",
  };
  const filter = { type: "or", children: [{ type: "and", children: [tag] }] };
  expect(InferenceFilterSchema.parse(filter)).toEqual(filter);
  expect(
    InferenceFilterSchema.safeParse({
      type: "and",
      children: [{ ...tag, key: "" }],
    }).success,
  ).toBe(false);
});
