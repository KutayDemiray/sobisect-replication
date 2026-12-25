"""Turn a syzbot crash report into ranked suspicious functions.

This replaces Fonte's failing-test coverage for kernel crashes. It reads only
the crash report, which exists before any fix, so it carries no fix knowledge.

The rules here were fixed before looking at any BIC label. Do not tune the
noise lists or weights against BIC recall on the evaluation set.
"""

from dataclasses import dataclass, asdict
import re

# v2: generated syscall tables are noise (not in Git).
# v3: KMSAN/KFENCE traces without "Call Trace:"; stall NMI backtraces; "Local variable" stacks.
POLICY = "stack-v3"

# Section weights. The crash site and its call trace matter most. For a
# use-after-free the bug is often where the object was freed, then allocated.
SECTION_WEIGHT = {"header": 1.0, "call": 1.0, "free": 0.7, "alloc": 0.5, "aux": 0.3}
# Shared kernel infrastructure keeps a small weight instead of being dropped:
# real bugs do live in mm/, sched/ and locking/, but most reports pass through them.
COMMON_FACTOR = 0.1

_LOC = r"(?P<file>[A-Za-z0-9_][\w./+\-]*\.(?:c|h|S|rs)):(?P<line>-?\d+)"
_FUNC = r"(?P<func>[A-Za-z_][\w.$]*)"
_OFFSET = r"\+0x[0-9a-f]+/0x[0-9a-f]+"
FRAME = re.compile(
    r"^\s*(?:\[\s*\d+\.\d+\]\s*)?(?:\[\s*[CT]\d+\]\s*)?(?:\?\s+)?"
    + _FUNC + "(?:" + _OFFSET + r")?(?:\s+\[(?P<module>[\w\-]+)\])?\s+" + _LOC
    + r"(?P<inline>\s+\[inline\])?\s*$"
)
# Crash-site lines: "BUG: KASAN: ... in f+0x1/0x2 file:1",
# "WARNING: CPU: 0 PID: 1 at file:1 f+0x1/0x2 file:1", "RIP: 0010:f+0x1/0x2 file:1",
# and inline sites "BUG: KASAN: ... in f file:1 [inline]".
HEADER_SITE = re.compile(r"(?:(?<=\s)|(?<=:))" + _FUNC + _OFFSET + r"\s+" + _LOC
                         + r"(?P<inline>)")
HEADER_INLINE = re.compile(r"(?:\bin\s+|^RIP:\s+0010:)" + _FUNC + r"\s+" + _LOC
                           + r"(?P<inline>\s+\[inline\])")
# Lockdep lines before any trace: " #0: ffff... (rtnl_mutex){+.+.}-{3:3}, at: f+0x1/0x2 file:1".
LOCK_SITE = re.compile(r"^\s*#\d+:\s+\S+\s+\(.*\)\S*, at:\s+" + _FUNC + "(?:" + _OFFSET
                       + r")?\s+" + _LOC + r"(?P<inline>\s+\[inline\])?")
REPORT_START = re.compile(
    r"^(?:BUG:|WARNING:|INFO:|Oops:|UBSAN:|KASAN:|KMSAN:|KCSAN:|general protection fault|"
    r"kernel BUG at|Unable to handle|unregister_netdevice:|possible deadlock)"
)
SECTION_START = (
    (re.compile(r"^\s*Call Trace:"), "call"),
    (re.compile(r"^\s*backtrace(?: \(crc [0-9a-f]+\))?:"), "call"),
    (re.compile(r"^\s*Allocated by task"), "alloc"),
    (re.compile(r"^\s*Freed by task"), "free"),
    (re.compile(r"^\s*(?:Second to last |Last )?potentially related work creation:"), "aux"),
    (re.compile(r"^\s*Uninit was (?:created|stored)"), "aux"),
    (re.compile(r"^\s*Local variable \S+ created at:"), "aux"),
)
STOP = re.compile(
    r"^\s*(?:Showing all locks held|Showing busy workqueues|Code disassembly|---\[ end trace|"
    r"The buggy address belongs to|Memory state around)"
)
# Stall reports put the useful stack in an NMI backtrace of another CPU. Read it
# only when nothing specific was found before it; otherwise it is a bystander.
NMI = re.compile(r"^\s*(?:NMI backtrace for cpu|Sending NMI from)")

# Reporting machinery: sanitizers, stack printing, syscall/interrupt entry,
# instrumentation wrappers and list checks. Dropped; still recorded.
NOISE_FILE_PREFIXES = (
    "mm/kasan/", "mm/kmsan/", "mm/kfence/", "mm/kmemleak.c", "kernel/kcsan/", "lib/ubsan.c",
    "lib/dump_stack.c", "lib/bug.c", "lib/list_debug.c", "lib/stackdepot.c",
    "kernel/panic.c", "kernel/stacktrace.c", "kernel/printk/", "kernel/kcov.c",
    "kernel/entry/", "arch/x86/entry/", "arch/x86/kernel/dumpstack.c",
    "arch/x86/kernel/traps.c", "arch/arm64/kernel/entry",
    "include/linux/instrumented.h", "include/linux/atomic/", "include/linux/kasan.h",
    "include/linux/kmsan.h", "include/linux/kmemleak.h", "include/linux/kcsan",
    "include/linux/entry-common.h", "include/linux/irq-entry-common.h",
    "include/linux/list.h", "include/linux/compiler", "include/asm-generic/",
    "arch/x86/include/asm/", "arch/x86/include/generated/",
)
NOISE_FUNC = re.compile(
    r"^(?:__(?:x64|ia32|arm64|se|do)_(?:compat_)?sys_|do_syscall_|entry_SYSCALL|"
    r"ret_from_fork|asm_|exc_|__sysvec_|sysvec_|dump_stack|print_report|kasan_|__kasan_|"
    r"kmsan_|__msan_|report_bug|__warn|warn_slowpath)"
)
# Shared infrastructure: scheduler, locking, RCU, timers, workqueues, kthreads,
# interrupts, allocators and page-fault handling. Kept with COMMON_FACTOR.
COMMON_FILE_PREFIXES = (
    "kernel/locking/", "kernel/sched/", "kernel/kthread.c", "kernel/workqueue.c",
    "kernel/softirq.c", "kernel/rcu/", "kernel/time/", "kernel/irq/", "kernel/smp.c",
    "arch/x86/kernel/process.c", "arch/x86/kernel/apic/", "arch/x86/mm/fault.c",
    "arch/x86/lib/", "include/linux/rcupdate.h", "include/linux/spinlock",
    "include/linux/rwlock", "include/linux/mutex.h", "include/linux/lockdep.h",
    "include/linux/sched.h", "include/linux/slab.h", "include/linux/refcount.h",
    "mm/slub.c", "mm/slab_common.c", "mm/slab.h", "mm/page_alloc.c", "mm/percpu.c",
    "mm/vmalloc.c", "mm/memory.c", "mm/util.c", "lib/refcount.c",
)


@dataclass(frozen=True)
class Frame:
    func: str
    file: str
    line: int
    section: str
    inline: bool
    tier: str  # "noise", "common" or "specific"


def _clean_func(name):
    # Drop compiler clones such as .isra.0, .constprop.0 and .cold.
    return name.split(".", 1)[0]


def tier(func, path):
    if path.startswith(NOISE_FILE_PREFIXES) or NOISE_FUNC.match(func):
        return "noise"
    if path.startswith(COMMON_FILE_PREFIXES):
        return "common"
    return "specific"


def _frame(match, section):
    func, path = _clean_func(match["func"]), match["file"]
    return Frame(func, path, int(match["line"]), section, bool(match["inline"]),
                 tier(func, path))


def parse_frames(report):
    """Return frames in report order: crash site, call trace, free, alloc, aux."""
    frames, section, seen_frames, report_seen = [], None, False, False
    for raw in report.splitlines():
        line = raw.rstrip()
        if STOP.match(line):
            break
        if NMI.match(line):
            if any(f.tier == "specific" for f in frames):
                break
            section = None  # Read the NMI backtrace as a fresh crash site + call trace.
            continue
        if seen_frames and REPORT_START.match(line):
            break  # A second report (e.g. a repeated memory leak); keep the first.
        started = next((name for pattern, name in SECTION_START if pattern.match(line)), None)
        if started:
            section = started
            continue
        if section is None:
            if REPORT_START.match(line) or line.startswith("RIP: 0010:"):
                report_seen = report_seen or bool(REPORT_START.match(line))
                site = HEADER_SITE.search(line) or HEADER_INLINE.search(line)
                if site:
                    frames.append(_frame(site, "header"))
                continue
            if LOCK_SITE.match(line):
                frames.append(_frame(LOCK_SITE.match(line), "aux"))
                continue
            if report_seen and FRAME.match(line):
                section = "call"  # KMSAN/KFENCE: frames follow the header with no "Call Trace:".
            else:
                continue
        match = FRAME.match(line)
        if match:
            frames.append(_frame(match, section))
            seen_frames = True
    return frames


def suspicious_functions(report):
    """Rank (func, file) pairs by section weight / (1 + rank in section).

    Ranks count only specific-tier frames, innermost first. Header sites have
    rank zero and merge with the call trace. Common-tier frames take the
    current rank without advancing it, and are scaled by COMMON_FACTOR.
    Returns kept functions (best first) and dropped noise frames.
    """
    frames = parse_frames(report)
    best, order, ranks = {}, [], {}
    if any(frame.section == "header" and frame.tier != "noise" for frame in frames):
        ranks["call"] = 1  # The crash site already holds rank zero.
    for frame in frames:
        if frame.tier == "noise":
            continue
        if frame.section == "header":
            rank = 0
        else:
            rank = ranks.get(frame.section, 0)
            if frame.tier == "specific":  # Allocator and lock frames do not push others down.
                ranks[frame.section] = rank + 1
        score = SECTION_WEIGHT[frame.section] / (1 + rank)
        if frame.tier == "common":
            score *= COMMON_FACTOR
        key = (frame.func, frame.file)
        entry = {"func": frame.func, "file": frame.file, "line": frame.line,
                 "section": frame.section, "rank": rank, "tier": frame.tier, "score": score}
        if key not in best:
            order.append(key)
            best[key] = entry
        elif score > best[key]["score"]:
            best[key] = entry
    kept = sorted((best[key] for key in order), key=lambda item: -item["score"])
    dropped = [asdict(frame) for frame in frames if frame.tier == "noise"]
    return {"policy": POLICY, "functions": kept, "dropped": dropped,
            "frame_count": len(frames)}
