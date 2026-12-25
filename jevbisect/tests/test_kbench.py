import json
import unittest

from jevbisect import kbench, kbench_prepare, kernel_history, stacktrace

WARNING_REPORT = """\
------------[ cut here ]------------
WARNING: mm/page-writeback.c:2710 at __folio_mark_dirty+0x1fb/0xe00 mm/page-writeback.c:2710, CPU#0: syz.2.669/7619
Modules linked in:
RIP: 0010:__folio_mark_dirty+0x1fb/0xe00 mm/page-writeback.c:2710
Call Trace:
 <TASK>
 block_dirty_folio+0x17a/0x1d0 fs/buffer.c:754
 wp_page_shared mm/memory.c:3945 [inline]
 do_wp_page+0x265e/0x4970 mm/memory.c:4148
 exc_page_fault+0x82/0x100 arch/x86/mm/fault.c:1532
 asm_exc_page_fault+0x26/0x30 arch/x86/include/asm/idtentry.h:618
RIP: 0033:0x7f07eafd7398
 </TASK>
"""

KASAN_REPORT = """\
==================================================================
BUG: KASAN: slab-use-after-free in atomic_read include/linux/atomic/atomic-instrumented.h:32 [inline]
BUG: KASAN: slab-use-after-free in get_pages fs/f2fs/f2fs.h:2718 [inline]
BUG: KASAN: slab-use-after-free in f2fs_write_end_io+0x9b9/0xb60 fs/f2fs/data.c:364
Read of size 4 at addr ffff88804357d170 by task kworker/u4:4/45
Call Trace:
 <TASK>
 dump_stack_lvl+0xe8/0x150 lib/dump_stack.c:120
 kasan_report+0x118/0x150 mm/kasan/report.c:595
 f2fs_write_end_io+0x9b9/0xb60 fs/f2fs/data.c:364
 blk_update_request+0x57e/0xe60 block/blk-mq.c:1007
 process_one_work kernel/workqueue.c:3257 [inline]
 </TASK>

Allocated by task 5484:
 kasan_save_stack mm/kasan/common.c:56 [inline]
 __kmalloc_cache_noprof+0x3e2/0x700 mm/slub.c:5776
 f2fs_fill_super+0x8c/0x6ec0 fs/f2fs/super.c:4895

Freed by task 5484:
 kfree+0x1c0/0x660 mm/slub.c:6878
 kill_f2fs_super+0x5b6/0x6c0 fs/f2fs/super.c:5458

The buggy address belongs to the object at ffff88804357d000
 some_func+0x1/0x2 fs/never.c:1
"""

LEAK_REPORT = """\
BUG: memory leak
unreferenced object 0xffff88812a39dfc0 (size 64):
  backtrace (crc a2262fc6):
    kmemleak_alloc_recursive include/linux/kmemleak.h:44 [inline]
    slab_post_alloc_hook mm/slub.c:4958 [inline]
    percpu_ref_init+0x94/0x1e0 lib/percpu-refcount.c:76
    nfsd_create_serv+0xbe/0x260 fs/nfsd/nfssvc.c:605

BUG: memory leak
unreferenced object 0xffff88812a39e000 (size 64):
  backtrace (crc 0):
    other_leak+0x1/0x2 fs/other.c:1
"""

GPF_INLINE_RIP = """\
Oops: general protection fault, probably for non-canonical address 0xdffffc0000000004
RIP: 0010:vrm_uncharge mm/mremap.c:964 [inline]
RIP: 0010:__se_sys_mremap+0x25fa/0x2c00 mm/mremap.c:1752
"""

LOCK_REPORT = """\
WARNING: lock held when returning to user space!
1 lock held by syz-executor312/5239:
 #0: ffffffff8fc84b88 (rtnl_mutex){+.+.}-{3:3}, at: ethnl_act_cable_test+0x187/0x3f0 net/ethtool/cabletest.c:74
"""


KMSAN_REPORT = """\
F2FS-fs (loop0): Mounted with checkpoint version = 48b305e5
=====================================================
BUG: KMSAN: uninit-value in f2fs_new_node_page+0x14c5/0x1690 fs/f2fs/node.c:1341
 f2fs_new_node_page+0x14c5/0x1690 fs/f2fs/node.c:1341
 f2fs_new_inode_page+0xb6/0x100 fs/f2fs/node.c:1311
 f2fs_add_dentry fs/f2fs/dir.c:742 [inline]
 __x64_sys_symlink+0xe0/0x140 fs/namei.c:4714

Local variable new_ni created at:
 f2fs_alloc_nid+0xa4/0x1690 fs/f2fs/node.c:1317

CPU: 0 UID: 0 PID: 5782 Comm: syz-executor986 Not tainted 6.12.0-syzkaller
"""

STALL_REPORT = """\
rcu: INFO: rcu_preempt detected stalls on CPUs/tasks:
rcu: RCU grace-period kthread stack dump:
Call Trace:
 __schedule+0x1/0x2 kernel/sched/core.c:5328
 kthread+0x2/0x3 kernel/kthread.c:389
Sending NMI from CPU 1 to CPUs 0:
NMI backtrace for cpu 0
RIP: 0010:task_tick_fair+0x282/0x7c0 kernel/sched/fair.c:13046
Call Trace:
 nsim_dev_trap_report_work+0x1/0x2 drivers/net/netdevsim/dev.c:850
NMI backtrace for cpu 1
Call Trace:
 bystander+0x1/0x2 net/core/dev.c:1
"""


def names(result):
    return [item["func"] for item in result["functions"]]


class StackTraceTest(unittest.TestCase):
    def test_warning_site_ranks_first_and_drops_entry_frames(self):
        result = stacktrace.suspicious_functions(WARNING_REPORT)
        self.assertEqual(names(result)[:2], ["__folio_mark_dirty", "block_dirty_folio"])
        top = result["functions"][0]
        self.assertEqual((top["file"], top["section"], top["score"]),
                         ("mm/page-writeback.c", "header", 1.0))
        self.assertEqual(result["functions"][1]["score"], 0.5)  # The site holds rank 0.
        self.assertNotIn("asm_exc_page_fault", names(result))
        self.assertIn("asm_exc_page_fault", [f["func"] for f in result["dropped"]])
        common = {f["func"]: f for f in result["functions"] if f["tier"] == "common"}
        # mm/memory.c is common (kept, low weight); exc_* is noise (dropped).
        self.assertEqual(set(common), {"wp_page_shared", "do_wp_page"})

    def test_kasan_sections_and_stop_marker(self):
        result = stacktrace.suspicious_functions(KASAN_REPORT)
        by_name = {f["func"]: f for f in result["functions"]}
        self.assertEqual(by_name["f2fs_write_end_io"]["score"], 1.0)
        self.assertEqual(by_name["get_pages"]["section"], "header")
        self.assertNotIn("atomic_read", by_name)
        self.assertNotIn("dump_stack_lvl", by_name)
        self.assertEqual(by_name["kill_f2fs_super"]["section"], "free")
        self.assertAlmostEqual(by_name["kill_f2fs_super"]["score"], 0.7)
        self.assertAlmostEqual(by_name["f2fs_fill_super"]["score"], 0.5)
        self.assertNotIn("some_func", by_name)

    def test_leak_keeps_first_report_and_allocator_frames_do_not_push_rank(self):
        result = stacktrace.suspicious_functions(LEAK_REPORT)
        self.assertEqual(names(result)[0], "percpu_ref_init")
        self.assertEqual(result["functions"][0]["score"], 1.0)
        self.assertNotIn("other_leak", names(result))

    def test_inline_rip_and_lock_sites(self):
        self.assertIn("vrm_uncharge", names(stacktrace.suspicious_functions(GPF_INLINE_RIP)))
        lock = stacktrace.suspicious_functions(LOCK_REPORT)["functions"]
        self.assertEqual([(f["func"], f["section"]) for f in lock],
                         [("ethnl_act_cable_test", "aux")])

    def test_kmsan_frames_without_call_trace_header(self):
        result = stacktrace.suspicious_functions(KMSAN_REPORT)
        by_name = {f["func"]: f for f in result["functions"]}
        self.assertEqual(names(result)[0], "f2fs_new_node_page")
        self.assertEqual(by_name["f2fs_new_inode_page"]["section"], "call")
        self.assertIn("f2fs_add_dentry", by_name)
        self.assertEqual(by_name["f2fs_alloc_nid"]["section"], "aux")
        self.assertNotIn("__x64_sys_symlink", by_name)

    def test_stall_reads_first_nmi_backtrace_only(self):
        result = stacktrace.suspicious_functions(STALL_REPORT)
        self.assertIn("nsim_dev_trap_report_work", names(result))
        self.assertNotIn("bystander", names(result))

    def test_compiler_clone_suffix_removed(self):
        result = stacktrace.suspicious_functions(
            "Call Trace:\n foo.isra.0+0x1/0x2 fs/foo.c:3\n bar.cold+0x1/0x2 fs/bar.c:4\n")
        self.assertEqual(names(result), ["foo", "bar"])


C_FILE = """\
static int helper(int x);

static int helper(int x)
{
\treturn x + 1;
}

int
target(struct foo *f,
\t   int y)
{
\tif (y)
\t\treturn helper(y);
\treturn 0;
}
"""


class KernelHistoryTest(unittest.TestCase):
    def test_function_range_skips_prototypes_and_uses_line(self):
        self.assertEqual(kernel_history.function_range(C_FILE, "helper", 5), (3, 6))
        # Name at column 0 with the return type on the line above (kernel style).
        self.assertEqual(kernel_history.function_range(C_FILE, "target", 13), (9, 15))
        self.assertEqual(kernel_history.function_range(C_FILE, "target", -1), (9, 15))
        self.assertIsNone(kernel_history.function_range(C_FILE, "arget", 13))
        self.assertIsNone(kernel_history.function_range(C_FILE, "absent", 3))

    def test_function_range_braces_one_liners_and_no_guessing(self):
        text = ("static inline void bar(void) {}\n"          # 1
                "static const char *s = \"}\";\n"           # 2
                "int baz(int x)\n"                           # 3
                "{\n"                                        # 4
                "\tstruct a v = {\n"                         # 5
                "};\n"                                       # 6: col-0 '};' inside the body
                "\tif (x) { /* } */ return '}'; }\n"         # 7
                "\treturn 0;\n"                              # 8
                "}\n"                                        # 9
                "int a(void)\n{\n\treturn 1;\n}\n")          # 10-13
        self.assertEqual(kernel_history.function_range(text, "bar", 1), (1, 1))
        self.assertEqual(kernel_history.function_range(text, "baz", 8), (3, 9))
        # The reported line is in baz, not a: refuse instead of using a's first definition.
        self.assertIsNone(kernel_history.function_range(text, "a", 8))
        self.assertEqual(kernel_history.function_range(text, "a", -1), (10, 13))

    def test_history_cache_serves_smaller_top_and_ignores_other_policies(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            cached = {"policy": [stacktrace.POLICY, kernel_history.POLICY], "top": 20,
                      "bug_id": "b", "anchor": "a" * 40,
                      "records": [{"func": f"f{i}"} for i in range(20)]}
            (Path(tmp) / "b.json").write_text(json.dumps(cached))
            bug = {"bug_id": "b"}
            hit = kernel_history.bug_history(bug, "/nonexistent", 5, tmp)
            self.assertEqual([r["func"] for r in hit["records"]], ["f0", "f1", "f2", "f3", "f4"])
            self.assertEqual(hit["top"], 5)
            cached["policy"] = ["stack-v0", kernel_history.POLICY]
            (Path(tmp) / "b.json").write_text(json.dumps(cached))
            with self.assertRaises(Exception):  # Stale policy: recomputes, needs a real repo.
                kernel_history.bug_history(bug, "/nonexistent", 5, tmp)

    def test_fonte_votes_decay_with_depth(self):
        records = [{"score": 1.0, "history": ["a", "b"]}, {"score": 0.5, "history": ["b"]},
                   {"score": 0.3, "history": None}]
        votes = kernel_history.fonte_scores(records)
        self.assertAlmostEqual(votes["a"], 1.0)
        self.assertAlmostEqual(votes["b"], 0.9 + 0.5)
        self.assertEqual(kernel_history.fonte_scores(records, uniform_votes=True)["b"], 1.9)

    def test_issue_drops_machine_state_and_repeat_counter(self):
        issue = kbench_prepare.issue_from_crash("WARNING in foo (3)", WARNING_REPORT)
        self.assertEqual(issue["title"], "WARNING in foo")
        self.assertIn("block_dirty_folio", issue["description"])
        self.assertNotIn("RIP: 0033", issue["description"])
        self.assertNotIn("Modules linked in", issue["description"])
        self.assertNotIn("some_func", kbench_prepare.issue_from_crash("t", KASAN_REPORT)["description"])

    def test_issue_cap_keeps_whole_lines_and_marks_cut(self):
        report = "BUG: x in f+0x1/0x2 a.c:1\nCall Trace:\n" + "".join(
            f" frame{i}+0x1/0x2 fs/file{i}.c:{i}\n" for i in range(500))
        issue = kbench_prepare.issue_from_crash("BUG: x", report, max_bytes=1000)
        self.assertLessEqual(len(issue["description"].encode()), 1000)
        self.assertTrue(issue["description"].endswith(kbench_prepare.TRUNCATION_MARK))
        self.assertIn("frame0+0x1/0x2 fs/file0.c:0", issue["description"])
        short = kbench_prepare.issue_from_crash("t", "BUG: y\n", max_bytes=1000)
        self.assertNotIn(kbench_prepare.TRUNCATION_MARK, short["description"])

    def test_renamed_file_uses_line_log_path_and_never_whole_patch(self):
        from unittest.mock import patch
        diff = ("diff --git a/old/x.c b/old/x.c\n--- a/old/x.c\n+++ b/old/x.c\n@@ -1 +1 @@\n-a\n+b\n"
                "diff --git a/other.c b/other.c\n--- a/other.c\n+++ b/other.c\n@@ -1 +1 @@\n-c\n+d\n")
        history = {"anchor": "a" * 40, "records": [
            {"file": "new/x.c", "range": [1, 3], "history": ["s1"]}]}
        with patch.object(kbench_prepare, "_line_log_paths", return_value={"s1": "old/x.c"}):
            kept, info = kbench_prepare._filter_followed("/r", history, "s1", diff, {"new/x.c"})
        self.assertIn("old/x.c", kept)
        self.assertNotIn("other.c", kept)
        self.assertEqual(info["filter_fallback"], "line-log path")
        with patch.object(kbench_prepare, "_line_log_paths", return_value={}), \
                self.assertRaises(ValueError):
            kbench_prepare._filter_followed("/r", history, "s1", diff, {"new/x.c"})

    def test_cap_lines_for_long_commit_messages(self):
        text = "subject\n\n" + "\n".join(f"line {i} " + "x" * 50 for i in range(300))
        capped = kbench_prepare.cap_lines(text, kbench_prepare.MESSAGE_MAX_BYTES,
                                          kbench_prepare.MESSAGE_MARK)
        self.assertLessEqual(len(capped.encode()), kbench_prepare.MESSAGE_MAX_BYTES)
        self.assertTrue(capped.startswith("subject\n"))
        self.assertTrue(capped.endswith(kbench_prepare.MESSAGE_MARK))
        self.assertEqual(kbench_prepare.cap_lines("short", 100, "M"), "short")

    def test_labels_path_is_per_input(self):
        self.assertEqual(kbench_prepare.labels_path("d/x/input.json").as_posix(),
                         "d/x/input.labels.json")

    def test_candidates_group_files_per_commit(self):
        touched = kbench_prepare.candidates({"records": [
            {"func": "f", "file": "a.c", "history": ["x", "y"]},
            {"func": "g", "file": "b.c", "history": ["y"]},
            {"func": "h", "file": "c.c", "history": None}]})
        self.assertEqual(touched, {"x": {"a.c": {"f"}}, "y": {"a.c": {"f"}, "b.c": {"g"}}})


class KbenchTest(unittest.TestCase):
    def test_parse_fixes_formats(self):
        message = ("x: fix\n\nFixes: 82e11e857be3 (\"nilfs2: add trim\")\n"
                   "Fixes: 82E11E857BE3 (\"duplicate\")\n  Fixes: abcdef1\n"
                   "Not-Fixes: 1234567\nReported-by: syzbot+abc@x\n")
        self.assertEqual(kbench.parse_fixes(message), [
            {"sha_prefix": "82e11e857be3", "subject": "nilfs2: add trim"},
            {"sha_prefix": "abcdef1", "subject": ""}])

    def test_tree_name(self):
        self.assertEqual(kbench.tree_name(
            "git://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git"), "torvalds/linux")
        self.assertEqual(kbench.tree_name(
            "https://git.kernel.org/pub/scm/linux/kernel/git/next/linux-next.git/log/?id=0b58"),
            "next/linux-next")

    def test_slim_separates_inputs_from_labels(self):
        data = {"fixCommits": [{"hashValue": "f" * 40, "title": "fix"}],
                "causeCommit": {"hashValue": "c" * 40, "title": "cause"},
                "crashes": [{"kernelSourceGit": "git://git.kernel.org/pub/scm/linux/kernel/git/"
                                                "torvalds/linux.git", "kernelSourceCommit": "a" * 40}],
                "patchMessage": "fix\n\nFixes: 0123456789ab (\"bad\")\n",
                "parentOfFixCommit": "e" * 40, "patchModifiedFiles": ["fs/x.c"]}
        row = {"bugId": "b1", "title": "WARNING in x", "status": "fixed",
               "syzbotCrashReport": "WARNING: ...", "syzbotData": json.dumps(data)}
        bug = kbench.slim(row, frozenset({"b1"}))
        self.assertTrue(bug["lkbench_2512"])
        self.assertEqual(bug["inputs"]["crash_commit"], "a" * 40)
        self.assertEqual(bug["inputs"]["crash_tree"], "torvalds/linux")
        serialized = json.dumps(bug["inputs"])
        for leak in ("0123456789ab", "f" * 40, "c" * 40, "e" * 40, "fs/x.c"):
            self.assertNotIn(leak, serialized)
        self.assertEqual(bug["labels"]["syzbot_cause"], "c" * 40)
        self.assertEqual(kbench.select([bug]), [bug])


if __name__ == "__main__":
    unittest.main()
