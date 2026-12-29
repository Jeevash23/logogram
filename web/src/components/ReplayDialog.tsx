import { useState } from "react";

import type { ModelRef } from "../api/types";
import { useStageDevices } from "../lib/hooks";
import { useStore } from "../store/app";
import { Button, Dialog, Field, Input, Select } from "./ui";
import s from "../views/views.module.css";

const deviceName = (d: string) => (d === "cpu" ? "CPU" : d);

/** Run a patching or ablation run again with its layers split over several workers on this machine. */
export function ReplayDialog({ open, onOpenChange, runId, model, busy }: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  runId: string;
  model: ModelRef;
  busy: boolean;
}) {
  const available = useStageDevices(open);
  // Pythia-70M computes in float64, which Apple's GPUs don't have.
  const devices = available.filter((d) => model.id !== "EleutherAI/pythia-70m" || d !== "mps");
  const [stages, setStages] = useState(["cpu", "cpu"]);
  const [slice, setSlice] = useState("");
  const chosen = stages.map((d) => (devices.includes(d) ? d : "cpu"));
  const rows = slice === "" ? null : Number(slice);
  const validRows = rows === null || (Number.isInteger(rows) && rows >= 1 && rows <= 4096);
  return (
    <Dialog
      open={open}
      onOpenChange={onOpenChange}
      title="Distributed replay"
      description="Run this experiment again with its layers in separate workers on this machine, each running a consecutive group. It is experimental."
      footer={<>
        <Button onClick={() => onOpenChange(false)}>Cancel</Button>
        <Button variant="primary" disabled={busy || !validRows} onClick={() => { onOpenChange(false); void useStore.getState().rerunRun(runId, chosen, rows); }}>
          Replay on {stages.length === 2 ? "two" : stages.length} stages
        </Button>
      </>}
    >
      <p>The new run uses raw weights in float32, whatever this run used, so its numbers can differ. Choose a separate GPU for each stage to share the work between them.</p>
      <div className={s.grid2}>
        <Field label="Local stages">
          <Select value={stages.length} onChange={(e) => setStages(Array.from({ length: Number(e.target.value) }, (_, i) => chosen[i] ?? devices[i + 1] ?? "cpu"))}>
            {Array.from({ length: 15 }, (_, i) => <option key={i} value={i + 2}>{i + 2}</option>)}
          </Select>
        </Field>
        <Field label="Rows per microbatch">
          <Input type="number" placeholder="Whole batch" min={1} max={4096} value={slice} onChange={(e) => setSlice(e.target.value)} />
        </Field>
        {chosen.map((selected, i) => (
          <Field key={i} label={stages.length === 2 ? (i ? "Last layers" : "First layers") : `Stage ${i + 1}`}>
            <Select value={selected} onChange={(e) => setStages(stages.map((d, j) => (i === j ? e.target.value : d)))}>
              {devices.map((d) => <option key={d} value={d}>{deviceName(d)}</option>)}
            </Select>
          </Field>
        ))}
      </div>
      <p className={s.small}>
        {validRows
          ? "Use fewer rows than the batch size to overlap stages. Changing the batch shape can affect the last digits."
          : "Enter a whole number from 1 to 4096 or leave the field empty."}
      </p>
    </Dialog>
  );
}
