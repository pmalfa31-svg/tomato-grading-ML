(() => {
  "use strict";

  let currentState = null;
  let beltTimer = null;
  let sliderDebounce = null;

  const el = {
    engineBadge: document.getElementById("engine-badge"),
    btnModeStandard: document.getElementById("btn-mode-standard"),
    btnModeCherry: document.getElementById("btn-mode-cherry"),
    btnBeltToggle: document.getElementById("btn-belt-toggle"),
    btnStep1: document.getElementById("btn-step-1"),
    btnStep10: document.getElementById("btn-step-10"),
    beltSpeed: document.getElementById("belt-speed"),
    btnReset: document.getElementById("btn-reset"),
    errorBanner: document.getElementById("error-banner"),
    recipeSummary: document.getElementById("active-recipe-summary"),
    maskBadge: document.getElementById("mask-badge"),
    presetGrid: document.getElementById("preset-grid"),
    standardControls: document.getElementById("standard-controls"),
    cherryControls: document.getElementById("cherry-controls"),
    cherryColorGrid: document.getElementById("cherry-color-grid"),
    spectrumWindow: document.getElementById("spectrum-window"),
    sliderMinRipeness: document.getElementById("slider-min-ripeness"),
    sliderMaxRipeness: document.getElementById("slider-max-ripeness"),
    minRipenessReadout: document.getElementById("min-ripeness-readout"),
    maxRipenessReadout: document.getElementById("max-ripeness-readout"),
    chkEjectAnomaly: document.getElementById("chk-eject-anomaly"),
    sliderMinConf: document.getElementById("slider-min-conf"),
    minConfReadout: document.getElementById("min-conf-readout"),
    previewYieldText: document.getElementById("preview-yield-text"),
    previewKeepBar: document.getElementById("preview-keep-bar"),
    previewGradeChips: document.getElementById("preview-grade-chips"),
    plcRegistersJson: document.getElementById("plc-registers-json"),
    latencyBadge: document.getElementById("latency-badge"),
    kpiValid: document.getElementById("kpi-valid"),
    kpiKept: document.getElementById("kpi-kept"),
    kpiEjected: document.getElementById("kpi-ejected"),
    kpiAnomalies: document.getElementById("kpi-anomalies"),
    lastFruitCard: document.getElementById("last-fruit-card"),
    eventsTbody: document.getElementById("events-tbody"),
  };

  function ripenessColorLabel(pct) {
    if (pct < 15) return "Green";
    if (pct < 40) return "Yellow-Green";
    if (pct < 65) return "Orange-Yellow";
    if (pct < 85) return "Red-Orange";
    return "Full Red";
  }

  function showError(message) {
    if (!message) {
      el.errorBanner.classList.add("hidden");
      el.errorBanner.textContent = "";
      return;
    }
    el.errorBanner.textContent = message;
    el.errorBanner.classList.remove("hidden");
  }

  async function postJson(url, body) {
    showError("");
    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body || {}),
    });
    const payload = await res.json();
    if (!res.ok) {
      showError(payload.error || `Request failed (${res.status})`);
      return null;
    }
    return payload;
  }

  function stopBelt() {
    if (beltTimer !== null) {
      clearInterval(beltTimer);
      beltTimer = null;
    }
    el.btnBeltToggle.classList.remove("running");
    el.btnBeltToggle.textContent = "\u25B6 RUN BELT";
  }

  function startBelt() {
    stopBelt();
    const intervalMs = Number(el.beltSpeed.value) || 260;
    el.btnBeltToggle.classList.add("running");
    el.btnBeltToggle.textContent = "\u23F8 PAUSE BELT";
    beltTimer = setInterval(async () => {
      const nextState = await postJson("/api/conveyor/step", { count: 1 });
      if (nextState) renderState(nextState);
    }, intervalMs);
  }

  function pushStandardCustomRecipe() {
    let minVal = Number(el.sliderMinRipeness.value);
    let maxVal = Number(el.sliderMaxRipeness.value);
    if (minVal > maxVal) {
      maxVal = minVal;
      el.sliderMaxRipeness.value = String(maxVal);
    }
    const minConf = Number(el.sliderMinConf.value) / 100.0;
    const ejectAnom = Boolean(el.chkEjectAnomaly.checked);

    clearTimeout(sliderDebounce);
    sliderDebounce = setTimeout(async () => {
      const nextState = await postJson("/api/recipe/custom", {
        batch_mode: "standard",
        min_ripeness_pct: minVal,
        max_ripeness_pct: maxVal,
        allowed_grade_ids: [0, 1, 2, 3, 4],
        min_confidence: minConf,
        eject_on_size_anomaly: ejectAnom,
      });
      if (nextState) renderState(nextState);
    }, 60);
  }

  async function toggleCherryGrade(gradeId) {
    const active = currentState.active_recipe;
    const selected = new Set(active.allowed_grade_ids);
    if (selected.has(gradeId)) {
      if (selected.size === 1) {
        showError("At least one Cherry cultivar color must remain selected.");
        return;
      }
      selected.delete(gradeId);
    } else {
      selected.add(gradeId);
    }
    const nextState = await postJson("/api/recipe/custom", {
      batch_mode: "cherry",
      allowed_grade_ids: Array.from(selected).sort((a, b) => a - b),
      min_confidence: Number(el.sliderMinConf.value) / 100.0,
      eject_on_size_anomaly: Boolean(el.chkEjectAnomaly.checked),
    });
    if (nextState) renderState(nextState);
  }

  function renderPresets(state) {
    const mode = state.active_recipe.batch_mode;
    const activeId = state.active_recipe.recipe_id;
    const matching = state.presets.filter((p) => p.batch_mode === mode);
    el.presetGrid.innerHTML = "";
    for (const preset of matching) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "preset-card" + (preset.recipe_id === activeId ? " active" : "");
      const metaText =
        mode === "standard"
          ? `${preset.min_ripeness_pct}%–${preset.max_ripeness_pct}%`
          : `grades [${preset.allowed_grade_ids.join(", ")}]`;
      btn.innerHTML = `
        <span class="preset-title">${preset.name}</span>
        <span class="preset-meta">${metaText}</span>
      `;
      btn.addEventListener("click", async () => {
        const nextState = await postJson("/api/recipe/preset", {
          preset_id: preset.recipe_id,
        });
        if (nextState) renderState(nextState);
      });
      el.presetGrid.appendChild(btn);
    }
  }

  function renderCherryCards(state) {
    const selected = new Set(state.active_recipe.allowed_grade_ids);
    const cherryGrades = state.taxonomy.filter((g) => g.batch_mode === "cherry");
    el.cherryColorGrid.innerHTML = "";
    for (const grade of cherryGrades) {
      const isSelected = selected.has(grade.grade_id);
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "cherry-card" + (isSelected ? " selected" : "");
      btn.innerHTML = `
        <div class="cherry-card-top">
          <span class="swatch-dot" style="background:${grade.swatch_hex}"></span>
          <span class="cherry-status-tag">${isSelected ? "KEEP" : "EJECT"}</span>
        </div>
        <div>
          <div style="font-weight:800;font-size:0.95rem">${grade.color_label}</div>
          <div style="color:#93a3b8;font-size:0.75rem;margin-top:2px">${grade.description}</div>
        </div>
      `;
      btn.addEventListener("click", () => toggleCherryGrade(grade.grade_id));
      el.cherryColorGrid.appendChild(btn);
    }
  }

  function renderLastFruit(events) {
    if (!events.length) {
      el.lastFruitCard.innerHTML = `
        <div class="last-fruit-empty">
          Press <strong>+1 FRUIT</strong> or <strong>RUN BELT</strong> to stream raw optical slices through the native C/C++17 PLC engine.
        </div>
      `;
      return;
    }
    const ev = events[0];
    const isKeep = ev.action === "keep";
    const ripenessInfo =
      ev.ripeness_pct !== null
        ? `${ev.ripeness_pct}% (${ev.ripeness_color_stage})`
        : `${ev.predicted_color_label} Cultivar`;
    const badgeText = isKeep
      ? "KEEP ON BELT"
      : `EJECT &rarr; NOZZLE #${ev.nozzle_id} @ STEP ${ev.trigger_encoder_step}`;

    el.lastFruitCard.innerHTML = `
      <div class="last-fruit-grid">
        <div class="fruit-identity">
          <span class="fruit-orb" style="background:${ev.swatch_hex}"></span>
          <div>
            <div style="font-weight:800;font-size:1.02rem">
              #${ev.event_id} &bull; ${ev.predicted_color_label} (${ev.predicted_grade_code})
            </div>
            <div style="color:#93a3b8;font-size:0.8rem;font-family:var(--mono)">
              ${ripenessInfo} &bull; Conf ${ev.confidence_pct}% &bull; Lane ${ev.channel_id} &bull; transit=${ev.transit_len}
            </div>
          </div>
        </div>
        <div class="decision-pill ${isKeep ? "decision-keep" : "decision-eject"}">
          ${badgeText}
        </div>
      </div>
    `;
  }

  function renderState(state) {
    currentState = state;
    const info = state.engine_info;
    const recipe = state.active_recipe;
    const isStandard = recipe.batch_mode === "standard";
    const tel = state.telemetry;
    const preview = state.batch_impact_preview;

    el.engineBadge.textContent =
      `NATIVE C/C++17 PLC (${info.library_name}) \u2022 RAM ${info.memory_profile.engine_bytes} B`;
    el.latencyBadge.textContent =
      `LATENCY ${isStandard ? info.standard_latency_us : info.cherry_latency_us} \u00B5s`;

    el.btnModeStandard.classList.toggle("active", isStandard);
    el.btnModeCherry.classList.toggle("active", !isStandard);
    el.standardControls.classList.toggle("hidden", !isStandard);
    el.cherryControls.classList.toggle("hidden", isStandard);

    el.recipeSummary.textContent = recipe.operator_summary;
    el.maskBadge.textContent = `MASK ${recipe.allowed_grades_mask_hex}`;

    renderPresets(state);

    if (isStandard) {
      const minR = Number(recipe.min_ripeness_pct);
      const maxR = Number(recipe.max_ripeness_pct);
      el.sliderMinRipeness.value = String(minR);
      el.sliderMaxRipeness.value = String(maxR);
      el.minRipenessReadout.textContent = `${minR}% (${ripenessColorLabel(minR)})`;
      el.maxRipenessReadout.textContent = `${maxR}% (${ripenessColorLabel(maxR)})`;
      el.spectrumWindow.style.left = `${minR}%`;
      el.spectrumWindow.style.width = `${Math.max(2, maxR - minR)}%`;
    } else {
      renderCherryCards(state);
    }

    el.chkEjectAnomaly.checked = Boolean(recipe.eject_on_size_anomaly);
    const minConfPct = Math.round(Number(recipe.min_confidence) * 100);
    el.sliderMinConf.value = String(minConfPct);
    el.minConfReadout.textContent = `${minConfPct}%`;

    el.previewYieldText.textContent =
      `${preview.expected_yield_pct}% KEEP (${preview.kept_fruits}/${preview.total_fruits})`;
    el.previewKeepBar.style.width = `${preview.expected_yield_pct}%`;
    el.previewGradeChips.innerHTML = preview.per_grade_breakdown
      .map(
        (g) => `
          <span class="grade-chip">
            <span class="swatch-dot" style="width:11px;height:11px;background:${g.swatch_hex}"></span>
            <strong>${g.color_label}</strong>: ${g.kept}/${g.total} kept
          </span>
        `
      )
      .join("");

    el.plcRegistersJson.textContent = JSON.stringify(recipe.plc_registers, null, 2);

    el.kpiValid.textContent = String(tel.valid_fruits);
    el.kpiKept.textContent = `${tel.kept_count} (${tel.yield_pct}%)`;
    el.kpiEjected.textContent = `${tel.ejected_count} (${tel.reject_pct}%)`;
    el.kpiAnomalies.textContent = `${tel.discarded_belt_transits} / ${tel.size_anomaly_count}`;

    renderLastFruit(state.recent_events);

    el.eventsTbody.innerHTML = state.recent_events
      .map((ev) => {
        const ripCell =
          ev.ripeness_pct !== null
            ? `${ev.ripeness_pct}% (${ev.ripeness_color_stage})`
            : ev.predicted_color_label;
        const reasonCell =
          ev.action === "keep"
            ? "pass"
            : `${ev.reason} (step ${ev.trigger_encoder_step})`;
        return `
          <tr>
            <td>${ev.event_id}</td>
            <td>L${ev.channel_id} / N${ev.nozzle_id}</td>
            <td>
              <span class="swatch-dot" style="width:10px;height:10px;background:${ev.swatch_hex};vertical-align:middle"></span>
              ${ev.predicted_color_label}
            </td>
            <td>${ripCell}</td>
            <td>${ev.confidence_pct}%</td>
            <td class="${ev.action === "keep" ? "tag-keep" : "tag-eject"}">${ev.action.toUpperCase()}</td>
            <td>${reasonCell}</td>
          </tr>
        `;
      })
      .join("");
  }

  el.btnModeStandard.addEventListener("click", async () => {
    stopBelt();
    const nextState = await postJson("/api/recipe/preset", {
      preset_id: "retail_ready_red_orange",
      reset_counters: true,
    });
    if (nextState) renderState(nextState);
  });

  el.btnModeCherry.addEventListener("click", async () => {
    stopBelt();
    const nextState = await postJson("/api/recipe/preset", {
      preset_id: "cherry_red_yellow_mix",
      reset_counters: true,
    });
    if (nextState) renderState(nextState);
  });

  el.btnBeltToggle.addEventListener("click", () => {
    if (beltTimer !== null) {
      stopBelt();
    } else {
      startBelt();
    }
  });

  el.beltSpeed.addEventListener("change", () => {
    if (beltTimer !== null) {
      startBelt();
    }
  });

  el.btnStep1.addEventListener("click", async () => {
    const nextState = await postJson("/api/conveyor/step", { count: 1 });
    if (nextState) renderState(nextState);
  });

  el.btnStep10.addEventListener("click", async () => {
    const nextState = await postJson("/api/conveyor/step", { count: 10 });
    if (nextState) renderState(nextState);
  });

  el.btnReset.addEventListener("click", async () => {
    stopBelt();
    const nextState = await postJson("/api/conveyor/reset", {});
    if (nextState) renderState(nextState);
  });

  el.sliderMinRipeness.addEventListener("input", pushStandardCustomRecipe);
  el.sliderMaxRipeness.addEventListener("input", pushStandardCustomRecipe);

  el.chkEjectAnomaly.addEventListener("change", () => {
    if (!currentState) return;
    if (currentState.active_recipe.batch_mode === "standard") {
      pushStandardCustomRecipe();
    } else {
      postJson("/api/recipe/custom", {
        batch_mode: "cherry",
        allowed_grade_ids: currentState.active_recipe.allowed_grade_ids,
        min_confidence: Number(el.sliderMinConf.value) / 100.0,
        eject_on_size_anomaly: Boolean(el.chkEjectAnomaly.checked),
      }).then((nextState) => {
        if (nextState) renderState(nextState);
      });
    }
  });

  el.sliderMinConf.addEventListener("input", () => {
    if (!currentState) return;
    if (currentState.active_recipe.batch_mode === "standard") {
      pushStandardCustomRecipe();
    } else {
      clearTimeout(sliderDebounce);
      sliderDebounce = setTimeout(async () => {
        const nextState = await postJson("/api/recipe/custom", {
          batch_mode: "cherry",
          allowed_grade_ids: currentState.active_recipe.allowed_grade_ids,
          min_confidence: Number(el.sliderMinConf.value) / 100.0,
          eject_on_size_anomaly: Boolean(el.chkEjectAnomaly.checked),
        });
        if (nextState) renderState(nextState);
      }, 60);
    }
  });

  fetch("/api/state")
    .then((res) => res.json())
    .then((state) => renderState(state))
    .catch((err) => showError(`Failed to load HMI state: ${err}`));
})();
