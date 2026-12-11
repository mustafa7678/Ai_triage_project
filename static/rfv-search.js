/* Symptom picker for the NHAMCS reason-for-visit fields.
 *
 * Type a symptom ("abdominal pain") and pick the matching code from the list,
 * or type a code directly. The chosen code travels in the hidden input, so the
 * model always receives the same value the training data used.
 */
(function () {
  "use strict";

  function debounce(fn, wait) {
    let timer;
    return function () {
      clearTimeout(timer);
      const args = arguments;
      timer = setTimeout(function () { fn.apply(null, args); }, wait);
    };
  }

  function build(box) {
    const input = box.querySelector(".rfv-input");
    const hidden = box.querySelector("input[type=hidden]");
    const badge = box.querySelector(".rfv-code");
    const list = box.querySelector(".rfv-results");

    let results = [];
    let rows = [];
    let active = -1;

    function close() {
      list.hidden = true;
      list.innerHTML = "";
      results = [];
      rows = [];
      active = -1;
      input.setAttribute("aria-expanded", "false");
    }

    function select(code, label) {
      hidden.value = code;
      input.value = label;
      badge.textContent = "Clear";
      badge.hidden = false;
      close();
    }

    function clear() {
      hidden.value = "";
      input.value = "";
      badge.hidden = true;
      badge.textContent = "";
      close();
      input.focus();
    }

    function highlight(index) {
      rows.forEach(function (row, i) {
        row.classList.toggle("bg-slate-800", i === index);
      });
      if (index >= 0 && rows[index]) rows[index].scrollIntoView({ block: "nearest" });
    }

    function render(found) {
      list.innerHTML = "";
      results = found;
      rows = [];
      if (!found.length) { close(); return; }

      found.forEach(function (result) {
        const row = document.createElement("button");
        row.type = "button";
        row.className = "rfv-row block w-full border-b border-slate-800 bg-transparent px-3 py-2.5 text-left text-slate-100 hover:bg-slate-800";
        row.setAttribute("role", "option");

        const title = document.createElement("b");
        title.className = "block text-xs font-semibold";
        title.textContent = result.description;
        const meta = document.createElement("span");
        meta.className = "mt-1 block text-[10px] text-slate-400";
        meta.textContent = result.group;

        row.appendChild(title);
        row.appendChild(meta);
        row.addEventListener("mousedown", function (event) {
          event.preventDefault();          // keep focus in the input
          select(result.code, result.description);
        });
        list.appendChild(row);
        rows.push(row);
      });

      list.hidden = false;
      input.setAttribute("aria-expanded", "true");
      active = -1;
    }

    const search = debounce(function () {
      const query = input.value.trim();
      fetch("/api/rfv?q=" + encodeURIComponent(query))
        .then(function (response) { return response.json(); })
        .then(function (data) { render(data.results || []); })
        .catch(function () { close(); });
    }, 150);

    input.addEventListener("focus", search);
    input.addEventListener("input", function () {
      badge.hidden = true;
      hidden.value = "";
      search();
    });

    function looksLikeCode(text) {
      return /^\d{3,4}(\.\d)?$/.test(text.trim());
    }

    /* Accept a code that was typed instead of picked from the list. */
    function acceptTypedCode() {
      const text = input.value.trim();
      if (!looksLikeCode(text) || hidden.value) return false;
      const exact = results.find(function (result) { return result.code === text; })
        || results.find(function (result) { return result.code === text + ".0"; });
      if (exact) {
        select(exact.code, exact.description);
      } else {
        hidden.value = text;                 // unknown code: keep what was typed
        badge.textContent = text + " ×";
        badge.hidden = false;
        close();
      }
      return true;
    }

    input.addEventListener("keydown", function (event) {
      if (event.key === "ArrowDown" || event.key === "ArrowUp") {
        if (!rows.length) return;
        event.preventDefault();
        active = event.key === "ArrowDown"
          ? (active + 1) % rows.length
          : (active - 1 + rows.length) % rows.length;
        highlight(active);
      } else if (event.key === "Enter") {
        if (active >= 0 && results[active]) {
          event.preventDefault();
          select(results[active].code, results[active].description);
        } else if (results.length) {
          event.preventDefault();
          select(results[0].code, results[0].description);
        } else {
          acceptTypedCode();
        }
      } else if (event.key === "Escape") {
        close();
      }
    });

    input.addEventListener("blur", function () {
      setTimeout(function () { acceptTypedCode(); close(); }, 120);
    });
    badge.addEventListener("click", clear);
  }

  document.querySelectorAll(".rfv-search").forEach(build);
})();
