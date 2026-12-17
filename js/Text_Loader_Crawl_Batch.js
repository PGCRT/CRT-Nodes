import { app } from "/scripts/app.js";

const MAX_BATCH = 64;
const TEXT_PREFIX = "text_output_";
const FILE_PREFIX = "file_name_";

const isManagedOutput = (name) =>
  typeof name === "string" && (name.startsWith(TEXT_PREFIX) || name.startsWith(FILE_PREFIX));

const getOutputLinks = (node, slotIndex) => {
  const links = [];
  const graphLinks = node.graph?.links;
  if (!graphLinks) {
    return links;
  }

  let entries;
  if (typeof graphLinks.values === "function" && typeof graphLinks.get === "function") {
    entries = graphLinks.values();
  } else if (Array.isArray(graphLinks)) {
    entries = graphLinks;
  } else {
    entries = Object.values(graphLinks);
  }

  for (const link of entries) {
    if (!link || link.origin_id !== node.id || link.origin_slot !== slotIndex) {
      continue;
    }
    if (link.target_id === undefined || link.target_id === null || link.target_id === -1) {
      continue;
    }
    links.push(link);
  }
  return links;
};

const syncOutputs = (node, preserveLinks = true) => {
  const widget = node.widgets?.find((item) => item.name === "batch_count");
  const rawCount = widget ? widget.value : node.batch_count ?? 1;
  const targetCount = Math.max(1, Math.min(MAX_BATCH, Math.round(Number(rawCount) || 1)));

  if (widget && Number(widget.value) !== targetCount) {
    widget.value = targetCount;
  }
  node.batch_count = targetCount;

  const desired = [];
  for (let index = 1; index <= targetCount; index += 1) {
    desired.push([TEXT_PREFIX + index, "STRING"]);
  }
  for (let index = 1; index <= targetCount; index += 1) {
    desired.push([FILE_PREFIX + index, "STRING"]);
  }

  const savedLinks = [];
  if (preserveLinks && node.graph) {
    for (let index = 0; index < (node.outputs?.length ?? 0); index += 1) {
      const output = node.outputs[index];
      if (!output || !isManagedOutput(output.name)) {
        continue;
      }
      for (const link of getOutputLinks(node, index)) {
        const targetNode = node.graph.getNodeById(link.target_id);
        if (targetNode) {
          savedLinks.push({ name: output.name, targetNode, targetSlot: link.target_slot });
        }
      }
    }
  }

  const currentNames = (node.outputs ?? []).map((output) => output?.name);
  const alreadySynced =
    currentNames.length === desired.length &&
    desired.every(([name], index) => currentNames[index] === name);

  if (!alreadySynced) {
    for (let index = (node.outputs?.length ?? 0) - 1; index >= 0; index -= 1) {
      const output = node.outputs[index];
      if (output && isManagedOutput(output.name)) {
        node.removeOutput(index);
      }
    }

    for (const [name, type] of desired) {
      node.addOutput(name, type);
    }

    if (savedLinks.length > 0 && node.graph) {
      const newIndexByName = new Map((node.outputs ?? []).map((output, index) => [output?.name, index]));
      for (const saved of savedLinks) {
        const newIndex = newIndexByName.get(saved.name);
        if (newIndex === undefined) {
          continue;
        }
        try {
          node.connect(newIndex, saved.targetNode, saved.targetSlot);
        } catch (error) {
          console.warn("[CRT] TextLoaderCrawlBatch could not restore a link after resizing outputs.", error);
        }
      }
    }
  }

  node.size = node.computeSize();
  node.setDirtyCanvas(true, true);
};

app.registerExtension({
  name: "CRT.TextLoaderCrawlBatch",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== "TextLoaderCrawlBatch") {
      return;
    }

    const originalOnNodeCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const result = originalOnNodeCreated?.apply(this, arguments);

      const batchCountWidget = this.widgets?.find((widget) => widget.name === "batch_count");
      if (batchCountWidget) {
        const initialValue = Math.max(1, Math.min(MAX_BATCH, Math.round(Number(batchCountWidget.value) || 1)));
        this.batch_count = initialValue;
        batchCountWidget.value = initialValue;

        const originalCallback = batchCountWidget.callback;
        batchCountWidget.callback = (value, ...args) => {
          const nextValue = Math.max(1, Math.min(MAX_BATCH, Math.round(Number(value) || 1)));
          batchCountWidget.value = nextValue;
          originalCallback?.call(batchCountWidget, nextValue, ...args);

          if (this.batch_count === nextValue) {
            return;
          }

          this.batch_count = nextValue;
          syncOutputs(this);
        };
      }

      syncOutputs(this);
      return result;
    };

    const originalOnConfigure = nodeType.prototype.onConfigure;
    nodeType.prototype.onConfigure = function () {
      const result = originalOnConfigure?.apply(this, arguments);
      syncOutputs(this);
      return result;
    };
  },
});
