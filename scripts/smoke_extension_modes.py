"""Final-build smoke test on one separate, marked Play fixture after a native resize."""

import json
import subprocess
from hashlib import sha256

from verify_extension import EXT, OUT, Panel, load, run


def check(panel: Panel) -> None:
    page = panel.page
    width = panel.js("innerWidth")
    subprocess.run([*panel.toolbar_command, "-Resize"], check=True)
    page.wait_for_timeout(600)
    new_width = panel.js("innerWidth")
    print("Native resize", width, new_width)
    assert new_width > width
    modes = panel.js("[...document.querySelector('select').options].map(option=>option.value)")
    assert len(modes) == 6
    panel.click("Fast")
    evidence = dict(
        widths=[width, new_width],
        build={
            file.name: sha256(file.read_bytes()).hexdigest()
            for file in EXT.rglob("*")
            if file.is_file()
        },
        reports={},
    )
    for mode in modes:
        load(page, 5, 49)
        page.get_by_role("button", name="Mark", exact=True).click()
        page.get_by_test_id("cell-0-0").click()
        page.wait_for_timeout(240)
        panel.select(mode)
        panel.click("Start Agent")
        page.wait_for_timeout(110)
        result = panel.wait("DEAD_END", "COMPLETED")
        print(mode, result["state"], result["metrics"]["verified"])
        assert result["metrics"]["verified"] > 0
        cell = page.get_by_test_id("cell-0-0")
        assert (
            cell.get_attribute("data-queen") == "true" or cell.get_attribute("data-mark") == "true"
        )
        evidence["reports"][mode] = result
    (OUT / "final-smoke.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    run(check)
