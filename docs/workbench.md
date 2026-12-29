# The workbench

An open project fills the workbench. Across the top are the project (and **All projects**, the
logogram at the left), the three workspaces, and the tools: **History**, **Commands** (Ctrl/⌘ K),
**Help** and the appearance. Under them are the open workspace's tabs, the loaded model and the
dataset in use, and **Inspector**. The status line at the bottom shows the job in progress and
the connection to Logogram.

The open workspace is filled in ink, and its tab is underlined in ink. One red, the signal, marks
what an intervention changes and the cell you have chosen to change, as a figure in a paper
would. Green means a loaded model. Effects use a diverging cobalt to amber scale, always with its
legend, and nothing else does.

For a first experiment without a download, choose **All projects → Open induction toy**.
Load **toy-induction** from Local models, then run **Which heads restore the answer?**.
Two heads are wired to copy the pattern. Each should restore the full gap on its own,
and the other heads should have effects near zero. This tests the measurement on a known
circuit. Open the GPT-2 examples to investigate a trained model.

## Explore: look inside the model

* **Model** draws the model map with the model's real dimensions: one row per layer, from layer
  0 at the top, with its residual stream, each attention head, the attention output and the
  MLP. With a run open it is colored by that run's results; **Architecture** shows the structure
  alone. Queries, keys, values, neurons, sets of sites and edges have no cell of their own on the
  map: the run's results show them. **One layer** opens a layer's diagram, connected the way the
  model was measured to add attention and the MLP into the residual stream when it loaded (one
  after the other, or both from the same input). Choose components and **Add to experiment** to
  stage them: the experiment form then measures them, each on its own, or tests them together as
  a circuit. **Save selection** keeps named sites and notes in the project's research notes, and
  **Pin for comparison** keeps a head for Head comparison.
* **Attention** shows where a head attends on the prompts, as a heatmap of query against key
  tokens. **Find heads by what they attend to** scores every head as a previous-token,
  duplicate-token and induction head on seeded random sequences (see
  [find induction heads](guides/find-induction-heads.md)).
* **Head comparison** shows two pinned heads' attention side by side, on the same prompt and the
  same ink scale. Attention weights say where a head reads; whether that matters is for an
  intervention to measure.
* **Layer predictions** reads what each layer would predict through the model's final
  normalization and unembedding, the [logit lens](concepts/logit-lens-and-model-checks.md), for
  models where that reproduces their output, or through a [tuned lens](concepts/tuned-lens.md)
  trained in the project (**Train a tuned lens…**).
* **Features** finds a published sparse autoencoder or transcoder by its release and id, in the
  catalogue of SAELens's registry that ships with Logogram, or by its Hugging Face repository and
  folder, or one [trained in the project](concepts/sae-training.md) (**Train an SAE…**), loads
  it, measures how well it fits your prompts, and lists the features that fire on each token, with
  what one feature writes into the logits and the prompts where it fires most (see
  [SAE features](concepts/sae-features.md)).
* **Your text** reads any text without making a dataset: its tokens and the model's most likely
  next tokens after each, what each layer would predict at a chosen token, where a head attends,
  the SAE's features when one is loaded, and **Continue the text**, which shows what the model
  writes next: 1 to 64 new tokens, each the most likely one (a tie goes to the lowest token id),
  the whole text read again for each, and, with an SAE loaded, a second continuation with one of
  its features added (see [steering](concepts/steering.md)). Nothing is saved.
* **Corpus** keeps plain texts in the project, from a file, a Hugging Face dataset's file or a
  dataset's prompts, pages and searches them, and finds where a unit is most active in them: an MLP
  neuron, a feature of the loaded SAE, a saved direction or an attention head, with a histogram of
  its values and the tokens around each example shaded by its value (see
  [corpora and representations](concepts/corpora-and-representations.md)). An example opens in
  **Your text**.
* **Representations** reads the activation at one site and token of each prompt or text, draws
  them on two of their principal components, saves a component or the difference between two
  classes' means as a direction, and exports the activations. It lists the project's directions,
  with what made each, where and on which model, and renames and deletes them.

## Experiment: set up what runs

* **Prompts** lists a dataset's prompt pairs token by token, marks the tokens that differ, and
  says which pairs can't be used, and why. A pair whose prompts have different lengths can be used
  when its positions are labelled in both prompts, and the view shows both prompts' labels (see
  [pairs of different lengths](concepts/activation-patching.md#pairs-of-different-lengths)).
  **Generate a task** writes a seeded dataset for one of six classic tasks (IOI, greater-than,
  docstrings, gendered pronouns, subject-verb agreement, factual recall); **Import JSONL** and
  **Single pair** add your own. Edits to pairs stay in the tab until they are saved as a new
  dataset: a dataset file never changes, since runs record its hash. **Rename…** and
  **Delete…**, here and in the dataset menu of the header, rename or delete the dataset file
  chosen. Runs keep their own copy of the prompts they ran on, so neither changes a run. A saved
  draft or a queued run that names the file keeps it, since it would fail or run on other
  prompts: the refusal names them, to change or take out of the queue first.
* **Baseline** runs the model on the clean and corrupt prompts without intervening, to confirm the
  behavior exists before measuring what carries it.
* **Configure** is the experiment form: the method and its choices, what to sweep, the metric and
  its normalization, the statistics, and the data and model (with the chat template, for models
  made for chat). Beside it, a summary says what will run, how much work it is (for edge
  attribution, the graph's size and the passes and memory a batch needs; for ACDC, the passes
  and about how long they take here), whether a batch fits in memory, whether the baseline was
  checked, and what is still missing, above **Run**.
  While another job runs, **Run** reads **Queue**. Ctrl/⌘ Z and Ctrl/⌘ Shift Z undo and redo
  changes to the form. When an action elsewhere replaces the form (**Patch here**, **Edit and
  rerun**, staged sites), a notice offers to undo it. A form that isn't saved is kept in this
  browser for each project, and comes back when the project opens again, until it is saved, run
  or queued.
* **Spec** shows the complete `spec.json` of the form or of the open run: what the app, `logogram
  run` and the Python API all execute. See [the spec reference](reference/spec.md).

## Evidence: read what happened

* **Results** shows the open run: its title, method, baseline and notes, the map with its scale, the
  strongest or selected effect beside it, a forest plot of the strongest sites with their
  intervals, and the actions: **Check robustness**, **Verify top 10 by patching** (for attribution
  patching), **Verify top 20 by path patching** (for edge attribution), **Test the top sites as a
  circuit**, and **More**, which holds **Rerun**, **Sweep…**, the spec and the exports (the HTML
  report, figures and CSV; see [share a result](guides/share-results.md)). **Rerun** runs the spec again exactly as it ran, as
  a new run: when it finishes, a notice says whether every per-prompt value matches the original
  exactly, as `logogram run` does, and a difference offers the two runs' comparison. A failed or
  cancelled run offers **Rerun** too, beside **Edit and rerun**, which opens its spec in the form.
  A run over queries, keys or values shows a layer × head map, a run over neurons each layer's
  strongest neurons beside the distribution of all of them, and an
  [edge attribution](concepts/edge-attribution.md) run its strongest edges drawn between the
  components, its faithfulness curve and their verification by path patching. An
  [ACDC](concepts/acdc.md) run draws the circuit it found the same way, with the edges it kept and
  the circuit's faithfulness, and lists every edge with whether it was kept.
  Under the map, **The strongest effects, prompt by prompt** gives the 12 sites with the largest
  mean a row each and every prompt a column, so an effect carried by one kind of prompt shows.
  **Prompts by** groups the prompts by a field of their `meta`, such as the template, with each
  group's mean, interval and clean minus corrupt gap. It can also order them by that gap or by their
  number. A group of fewer than five prompts (or clusters, for a run that resamples them) has no
  interval. Group means are read after the fact, so they describe these prompts and test nothing.
  With more than 400 prompts only the means are drawn. Choosing a cell opens that site and that
  prompt.
  For a sweep of heads, **What the strongest heads read** gives the mean attention of the ten
  strongest from the last token to the first token and to each position labelled in the prompts,
  with intervals, beside each head's effect. **From** reads them from a labelled token instead, for
  a head that acts before the end of the prompt. Each prompt is read at its own labels, so prompts
  of different lengths are averaged together. A run doesn't keep attention, so this needs its model
  loaded. Attention shows where a head reads, not what that changes.
* **Compare runs** puts two runs side by side, or their difference, with paired differences
  prompt by prompt where they measured the same prompts (see
  [compare two runs](guides/compare-runs.md)). A direct attribution beside patching or ablation is
  drawn as each head's direct effect against its total effect.
* **Sweeps** shows a sweep: one spec run across several seeds, datasets or checkpoints, and which
  sites show consistent direction with overlapping intervals (see [sweeps](guides/sweeps.md)).
* **Research notes** keeps saved selections and notes, to reopen, edit or delete. **Save
  selection** (in Model) writes named sites, their exact positions, the model's settings, the run
  they came from and your observations to the project's `research.json`. A note changed meanwhile
  in another tab isn't overwritten: your text stays, to save as a separate note.

* **Graphs** lists the attribution graphs saved in the project, builds one from a finished run and
  opens Circuit Tracer or Logogram files (see
  [trace a cross-layer feature](guides/native-graphs.md)). It is experimental.

## Around the workspaces

* **The inspector**, at the right of Model, Attention and Results, shows the selected component
  or site: on a run, the exact intervention and metric, the effect with its interval, band and
  q-value, the sign flips, the distribution of per-prompt effects and the strongest and weakest
  prompts. On a window narrower than 1,120 pixels, **Inspector** opens it as a panel.
* **The token strip**, under most views, shows the current prompt pair token by token, lined up
  by their labels and last tokens when the two prompts have different lengths. **[** and **]**
  step through the prompts.
* **History** lists every run in the project, the queue, and drafts: search by title, name, id,
  method, model or dataset; rename (F2), star, archive, rerun or delete a run from its menu. A
  run's title, star and archive mark live beside its spec, which never changes. Deleting asks
  first, then removes the run's folder for good: there is no trash, since a deleted run kept out
  of sight would still travel with the project when it is shared. Runs derived from a deleted run
  stay, and say so. A run in progress, or a draft waiting in the queue, can't be deleted, from the
  app, `logogram delete` or Python alike. Taking a run out of the queue asks first too. A run
  whose spec can't be read is listed as unreadable, with what is wrong and how to fix it.
* **The project menu**, under the project's name, leads to **All projects**, opens another
  folder, and renames, closes or deletes the project. **Rename project…** changes the name in
  its `project.json`; the folder keeps its own. **Delete project…** says what it deletes (the
  folder and everything in it: its runs, drafts, datasets and queue) and needs the project's name
  typed. It deletes nothing while a run or its queue is running in the project, and nothing from
  a folder that also holds what Logogram doesn't make there, such as a repository's own files: it
  lists them instead.
* **All projects** lists the projects opened lately. Listing them reads each `project.json`, and
  writes nothing into them. A project whose folder can't be found (moved, deleted, or on a drive
  that isn't connected) stays in the list, marked *Folder not found*, until **Remove** takes it
  out; opening it says so, and offers to. Each other project's menu takes it out of the list (its
  folder stays as it is) or deletes it.
* **The address** keeps your place: the view, and the run it shows or the two it compares. Back
  and Forward move between views, a reload comes back to the same place, and **All projects**
  leads back to the open project as you left it.
* **Commands** (Ctrl/⌘ K) runs any action by name, or jumps to a head (`L9H9`).
* **Help** opens the guide, the walkthrough of the example, the keyboard shortcuts, these pages
  on GitHub, a problem report to paste into an issue, the system check, and About. The guide's
  first page, **Start here**, is for someone new: what Logogram can find out, then the IOI
  example's two prompts, what patching a head measures, the parts of a model and what the example
  finds, each in a figure that moves through its stages, and a first hour and what to try next.
  Its other pages draw the workbench, the map, the logogram and an interval. A figure plays while
  it is in view; its stages can be chosen one by one, with the arrow keys or the pointer, and
  **Pause** stops it. Under reduced motion
  it doesn't move: it shows the whole picture. The guide opens on Start here the first time in a
  session, the first screens offer it under the tagline, and **Learn the basics** in the commands
  opens it from anywhere. Its pages are part of the app, so they read the same without a network.
* **The walkthrough** shows the IOI example step by step at its own controls. Each step says when
  what it asks for is done (the baseline checked, a cell chosen), and pressing **Run** at the
  experiment's step goes on to the run's results by itself.
