import { expect, test } from "@playwright/test";
import path from "node:path";

test("analyzes an uploaded sample in one player and exports a report", async ({
  page,
}) => {
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  await page.goto("/");
  await expect(
    page.getByRole("heading", { name: "Traffic analysis" }),
  ).toBeVisible();
  await page.getByRole("button", { name: "Video", exact: true }).click();
  await page
    .locator("input[type=file]")
    .setInputFiles(path.resolve("../data/raw/street.webm"));
  await expect(page.getByAltText("Traffic source frame")).toBeVisible({
    timeout: 25_000,
  });
  await expect
    .poll(async () => page.locator("rect.box").count(), { timeout: 20_000 })
    .toBeGreaterThan(0);
  await page.getByRole("button", { name: "Pause" }).click();
  await expect(page.getByRole("button", { name: "Resume" })).toBeEnabled();
  await expect(page.locator(".fitted img")).toHaveCount(1);
  await expect(page.getByLabel("Top-down relative road scene")).toBeHidden();
  await page.screenshot({ path: "../docs/workspace.png" });
  const boxes = page.getByRole("button", { name: "Vehicle boxes" });
  await boxes.click();
  await expect(page.locator("rect.box")).toHaveCount(0);
  await expect(page.getByAltText("Traffic source frame")).toBeVisible();
  await boxes.click();
  await expect(page.locator("rect.box").first()).toBeAttached();
  const download = page.waitForEvent("download");
  await page.getByRole("button", { name: "Export", exact: true }).click();
  expect((await download).suggestedFilename()).toBe("driveforesight-json.json");
  await page.getByRole("button", { name: "Stop" }).click();
  await page.getByRole("button", { name: "Sessions", exact: true }).click();
  await expect(
    page.getByText("Uploaded video", { exact: false }).first(),
  ).toBeVisible();
  expect(errors).toEqual([]);
});

test("streams browser camera frames to backend and stops the camera", async ({
  page,
}) => {
  await page.goto("/");
  await page.getByRole("button", { name: "Video", exact: true }).click();
  await page.getByRole("button", { name: "Live camera" }).click();
  await expect(page.getByAltText("Traffic source frame")).toBeVisible({
    timeout: 25_000,
  });
  await page.getByRole("button", { name: "Stop" }).click();
  await expect(page.getByText("stopped", { exact: true })).toBeVisible();
});

test("plays the front dashcam sample and toggles the simulated radar guide", async ({
  page,
}) => {
  await page.goto("/");
  await page.getByRole("button", { name: "Video", exact: true }).click();
  await page.getByRole("button", { name: "Run sample" }).click();
  await expect(
    page.getByRole("heading", { name: "Front camera view" }),
  ).toBeVisible();
  await expect(page.getByAltText("Traffic source frame")).toBeVisible({
    timeout: 25_000,
  });
  await expect(page.locator(".radar-grid")).toHaveCount(0);
  await page.getByText("More tools", { exact: true }).click();
  const toggle = page.getByRole("button", { name: "Radar guide" });
  await toggle.click();
  await expect(page.locator(".radar-grid")).toBeVisible();
  await expect
    .poll(() => page.locator(".radar-echo").count())
    .toBeGreaterThan(0);
  await toggle.click();
  await expect(page.locator(".radar-grid")).toHaveCount(0);
  await toggle.click();
  await expect(page.locator(".radar-grid")).toBeVisible();
  await page.getByRole("button", { name: "Stop" }).click();
});

test("reports the upload validation stage when a file is invalid", async ({
  page,
}) => {
  await page.goto("/");
  await page.locator("input[type=file]").setInputFiles({
    name: "broken.mp4",
    mimeType: "video/mp4",
    buffer: Buffer.from("invalid video"),
  });
  await expect(page.getByRole("alert")).toContainText(
    "Video upload or format validation",
  );
  await expect(page.getByRole("alert")).toContainText(
    "Video cannot be decoded",
  );
});

test("explains the highlighted highway vehicle and projected overlap", async ({
  page,
}) => {
  await page.goto("/");
  await page.getByRole("button", { name: "Run sample" }).click();
  const panel = page.locator(".assessment");
  await expect(panel.getByText("Estimated gap from us")).toBeVisible({
    timeout: 25_000,
  });
  await expect(panel.getByText(/About \d+–\d+ m/)).toBeVisible();
  const overlap = panel.getByText("Yes · possible overlap");
  await expect(overlap).toBeVisible({ timeout: 20_000 });
  await expect(
    panel.getByText(/the gap is closing and this vehicle projects/i),
  ).toBeVisible();
  await expect(page.locator(".timeline-overlap").first()).toBeAttached();
  await page.screenshot({
    path: "../runtime/dashcam-assessment.png",
    fullPage: true,
  });
  await page.getByRole("button", { name: "Stop" }).click();
});

test("separates road layers and lets the viewer switch to perspective", async ({
  page,
}) => {
  await page.goto("/");
  await page.getByRole("button", { name: "Run sample" }).click();
  const map = page.getByLabel("Top-down relative road scene");
  await expect(map).toBeHidden();
  await page.getByText("More tools", { exact: true }).click();
  await expect(map).toBeVisible();
  await expect(map.getByText("You", { exact: true })).toBeVisible();
  const guide = page.getByRole("button", { name: "Path guide" });
  await guide.click();
  await expect(map.locator(".map-guide")).toHaveCount(0);
  await guide.click();
  await expect(map.locator(".map-guide")).toHaveCount(1);
  const heat = page.getByRole("button", { name: "Overlap heat" });
  await expect(map.locator(".map-heat-spot").first()).toBeAttached({
    timeout: 20_000,
  });
  await heat.click();
  await expect(map.locator(".map-heat-spot")).toHaveCount(0);
  await heat.click();
  await page.getByRole("button", { name: "Switch to perspective" }).click();
  await expect(
    page.getByLabel("Perspective relative road scene"),
  ).toBeVisible();
  await page.getByRole("button", { name: "Switch to top view" }).click();
  await expect(map).toBeVisible();
  await page.getByRole("button", { name: "Pause" }).click();
  await page.screenshot({ path: "../runtime/road-layers.png", fullPage: true });
  await page.getByRole("button", { name: "Stop" }).click();
});

test("replays the collision clip and observes a pre-impact overlap", async ({
  page,
}) => {
  const alerts: number[] = [];
  page.on("websocket", (socket) =>
    socket.on("framereceived", ({ payload }) => {
      if (typeof payload !== "string") return;
      const packet = JSON.parse(payload);
      if (packet.type !== "frame") return;
      for (const event of packet.events) {
        if (event.type === "possible_overlap" && event.timestamp < 3.5)
          alerts.push(event.timestamp);
      }
    }),
  );
  await page.goto("/?clip=dashcam-collision");
  await expect(page.getByRole("combobox", { name: "Test clip" })).toHaveValue(
    "dashcam-collision",
  );
  await page.getByRole("button", { name: "Run sample" }).click();
  await expect(
    page.getByText("Impact around 3.5 s · manually marked"),
  ).toBeVisible();
  await expect(page.getByText("complete", { exact: true })).toBeVisible({
    timeout: 30_000,
  });
  expect(alerts[0]).toBeCloseTo(2.4, 1);
});

test("shows real flow, segmentation, depth and a local track in four synced views", async ({
  page,
}) => {
  await page.goto("/");
  const grid = page.getByLabel("Synchronized perception views");
  await expect(grid.getByRole("heading")).toHaveCount(4);
  await page.getByRole("button", { name: "Run sample" }).click();
  await expect(grid.locator(".flow-arrows line").first()).toBeAttached({
    timeout: 25000,
  });
  await expect(grid.getByAltText("Color-coded scene classes")).toBeVisible();
  await expect(
    grid.getByLabel("Color-coded relative depth samples"),
  ).toBeVisible();
  await expect(grid.locator(".local-path polyline").first()).toBeAttached();
  await page.getByRole("button", { name: "Pause" }).click();
  const images = await grid
    .locator(".tile-footage")
    .evaluateAll((nodes) =>
      nodes.map((node) => (node as HTMLImageElement).src),
    );
  expect(new Set(images).size).toBe(1);
  await page.screenshot({
    path: "../runtime/four-perception-views.png",
    fullPage: true,
  });
  await page.getByRole("button", { name: "Stop" }).click();
});

for (const name of ["lane-change", "follow-traffic"] as const) {
  test(`checks all four layers on the ${name} trajectory sample`, async ({
    page,
  }) => {
    await page.goto(`/?clip=trajectory-${name}`);
    await expect(page.getByRole("combobox", { name: "Test clip" })).toHaveValue(
      `trajectory-${name}`,
    );
    await page.getByRole("button", { name: "Run sample" }).click();
    const grid = page.getByLabel("Synchronized perception views");
    await expect(grid.locator(".flow-arrows line").first()).toBeAttached({
      timeout: 20000,
    });
    const segmentation = grid.getByAltText("Color-coded scene classes");
    await expect
      .poll(async () =>
        segmentation.evaluate((node) => {
          const image = node as HTMLImageElement;
          if (!image.complete || !image.naturalWidth) return 0;
          const canvas = document.createElement("canvas");
          canvas.width = image.naturalWidth;
          canvas.height = image.naturalHeight;
          const context = canvas.getContext("2d")!;
          context.drawImage(image, 0, 0);
          const { data } = context.getImageData(
            0,
            0,
            canvas.width,
            canvas.height,
          );
          const colors = new Set<number>();
          for (let i = 0; i < data.length; i += 4)
            colors.add((data[i] << 16) | (data[i + 1] << 8) | data[i + 2]);
          return colors.size;
        }),
      )
      .toBeGreaterThan(3);
    const depth = grid.getByLabel("Color-coded relative depth samples");
    await expect
      .poll(async () =>
        depth.evaluate((node) => {
          const canvas = node as HTMLCanvasElement;
          const { data } = canvas
            .getContext("2d")!
            .getImageData(0, 0, canvas.width, canvas.height);
          const colors = new Set<number>();
          for (let i = 0; i < data.length; i += 4)
            if (data[i + 3])
              colors.add((data[i] << 16) | (data[i + 1] << 8) | data[i + 2]);
          return colors.size;
        }),
      )
      .toBeGreaterThan(20);
    const trail = grid.locator(".local-path polyline").first();
    await expect
      .poll(
        async () =>
          ((await trail.getAttribute("points")) ?? "").split(" ").length,
      )
      .toBeGreaterThan(8);
    const track = grid.getByRole("combobox", { name: "Trajectory vehicle" });
    const locked = await track.inputValue();
    expect(locked).toMatch(/^\d+$/);
    await expect
      .poll(async () =>
        Number(
          await page
            .getByRole("slider", { name: "Seek timestamp" })
            .inputValue(),
        ),
      )
      .toBeGreaterThan(3);
    await expect(track).toHaveValue(locked);
    await page.getByRole("button", { name: "Pause" }).click();
    await grid.screenshot({
      path: `../runtime/trajectory-${name}/four-views.png`,
    });
    const enlarge = grid.getByRole("button", {
      name: "Enlarge Relative Depth",
    });
    await enlarge.click();
    const tile = grid.getByRole("region", { name: "Relative Depth" });
    await expect(tile).toHaveClass(/tile-expanded/);
    await tile.screenshot({
      path: `../runtime/trajectory-${name}/depth-detail.png`,
    });
    await page.getByRole("button", { name: "Stop" }).click();
  });
}

test("opens a warning at the saved lead-up, pauses playback and pins the same vehicle", async ({
  page,
}) => {
  await page.goto("/?clip=dashcam-collision");
  await expect(page.getByText(/cutting in from the right/)).toBeVisible();
  await page.getByRole("button", { name: "Run sample" }).click();
  const warning = page
    .getByRole("button", { name: /car #\d+.*possible overlap/i })
    .first();
  await expect(warning).toBeVisible({ timeout: 25_000 });
  const id = (await warning.innerText()).match(/#(\d+)/)?.[1];
  expect(id).toBeTruthy();
  await warning.click();
  const review = page.getByRole("region", { name: "Warning review" });
  await expect(review).toContainText(`car #${id}`);
  await expect(review).toContainText("before the warning");
  await expect(page.getByRole("button", { name: "Resume" })).toBeEnabled();
  await expect(page.getByLabel(`Highlighted car ${id}`)).toHaveCount(3);
  await expect(page.getByLabel(`Local trajectory for car ${id}`)).toBeVisible();
  await review.getByRole("button", { name: "Start of lead-up" }).click();
  await expect(review).toContainText("2.0 s before the warning");
  await expect(review).toContainText("Vehicle not tracked at this moment");
  await review.getByRole("button", { name: "At warning" }).click();
  await expect(page.getByLabel(`Highlighted car ${id}`)).toHaveCount(3);
  await expect(review).toContainText("The gap is closing");
  await page.screenshot({
    path: "../runtime/collision-warning-review.png",
    fullPage: true,
  });
  await review.getByRole("button", { name: "Back to playback" }).click();
  await expect(review).toHaveCount(0);
  await page.getByRole("button", { name: "Stop" }).click();
});
