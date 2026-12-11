/* Browser-only test simulation. This is not a clinical triage algorithm. */
(function () {
  "use strict";

  const form = document.querySelector("form");
  const labelOutput = document.getElementById("demo-triage-label");
  const levelOutput = document.getElementById("demo-triage-level");
  const scoreOutput = document.getElementById("demo-deviation-score");
  const noteOutput = document.getElementById("demo-triage-note");
  const detailsOutput = document.getElementById("demo-vital-details");

  const referenceBands = [
    { field: "TEMPF", label: "Temperature", min: 97.8, max: 99.1, unit: "F" },
    { field: "PULSE", label: "Pulse", min: 60, max: 100, unit: "bpm" },
    { field: "RESPR", label: "Breathing rate", min: 12, max: 18, unit: "/min" },
    { field: "BPSYS", label: "Systolic pressure", min: 90, max: 120, unit: "mmHg" },
    { field: "BPDIAS", label: "Diastolic pressure", min: 60, max: 80, unit: "mmHg" },
    { field: "POPCT", label: "Oxygen saturation", min: 95, max: 100, unit: "%" }
  ];

  const labels = {
    1: "Immediate",
    2: "Emergent",
    3: "Urgent",
    4: "Semi-urgent",
    5: "Nonurgent"
  };

  function getValue(field) {
    const input = form.elements.namedItem(field);
    if (!input || input.value.trim() === "") return NaN;
    const value = Number(input.value);
    return Number.isFinite(value) ? value : NaN;
  }

  function clearDetails() {
    detailsOutput.replaceChildren();
  }

  function renderNoAdultEstimate(message) {
    labelOutput.textContent = "Adult reference only";
    levelOutput.textContent = "No demo level";
    scoreOutput.textContent = "N/A";
    noteOutput.textContent = message;
    clearDetails();
  }

  function updateDemoTriage() {
    if (!form || !labelOutput || !levelOutput || !scoreOutput ||
        !noteOutput || !detailsOutput) {
      return;
    }

    const age = getValue("AGE");
    if (!Number.isFinite(age)) {
      renderNoAdultEstimate("Enter an age to run the adult-only test simulation.");
      return;
    }
    if (age < 18) {
      renderNoAdultEstimate(
        "This test simulation uses adult reference bands only. It does not estimate a level for people under 18."
      );
      return;
    }

    const measurements = referenceBands.map(function (band) {
      return { band: band, value: getValue(band.field) };
    });
    if (measurements.some(function (item) {
      return !Number.isFinite(item.value);
    })) {
      renderNoAdultEstimate("Enter all required vital signs to run the test simulation.");
      return;
    }

    let score = 0;
    clearDetails();
    measurements.forEach(function (measurement) {
      const band = measurement.band;
      const value = measurement.value;
      const distance = value < band.min
        ? band.min - value
        : value > band.max
          ? value - band.max
          : 0;
      const contribution = distance / (band.max - band.min);
      score += contribution;

      const item = document.createElement("li");
      item.className = "rounded-lg bg-slate-950/60 px-3 py-2";
      if (distance === 0) {
        item.textContent = band.label + ": within the demo band (" +
          band.min + "-" + band.max + " " + band.unit + ").";
      } else {
        item.textContent = band.label + ": " + distance.toFixed(1) + " " +
          band.unit + " outside the demo band; +" +
          contribution.toFixed(2) + " score.";
      }
      detailsOutput.appendChild(item);
    });

    let level;
    if (score === 0) {
      level = 5;
    } else if (score < 0.5) {
      level = 4;
    } else if (score < 1.5) {
      level = 3;
    } else if (score < 3) {
      level = 2;
    } else {
      level = 1;
    }

    labelOutput.textContent = labels[level];
    levelOutput.textContent = "IMMEDR level " + level;
    scoreOutput.textContent = score.toFixed(2);
    noteOutput.textContent =
      "MODEL:" +
      "RANDOM FOREST";
  }

  if (form && form.dataset.analysisRun === "true") {
    updateDemoTriage();
  }
})();
