// Pi extension: convert the session to ATIF when it ends.
// Captures only in projects that have an atif/ directory.
import type { ExtensionAPI } from "@mariozechner/pi-coding-agent";
import { spawn } from "node:child_process";
import { lstatSync, writeFileSync } from "node:fs";
import { join } from "node:path";

const DEFAULT_CMD = "uvx --from git+https://github.com/dramdass/atif-evals@v0.2.0 atif-evals";

export default function (pi: ExtensionAPI) {
  pi.on("session_shutdown", async (_event, ctx) => {
    const file = ctx.sessionManager.getSessionFile();
    const out = join(ctx.cwd, "atif");
    if (!file || !lstatSync(out, { throwIfNoEntry: false })?.isDirectory()) return;
    // Transcripts hold whatever the agent read, so keep them out of git.
    // An existing .gitignore is left alone.
    try {
      writeFileSync(join(out, ".gitignore"), "*\n", { flag: "wx" });
    } catch {}
    const [bin, ...args] = (process.env.ATIF_EVALS_CMD ?? DEFAULT_CMD).split(" ");
    // Detached so converting never delays pi's exit.
    spawn(bin, [...args, "convert", file, "--from", "pi-session", "--out", out], {
      detached: true,
      stdio: "ignore",
    })
      .on("error", () => {}) // a missing uvx must not crash pi on exit
      .unref();
  });
}
