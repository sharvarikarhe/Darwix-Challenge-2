const bootstrap = window.APP_BOOTSTRAP || { styles: {}, defaultStyle: "cinematic" };
const form = document.getElementById("story-form");
const statusBar = document.getElementById("status-bar");
const progressCount = document.getElementById("progress-count");
const progressLatest = document.getElementById("progress-latest");
const progressFill = document.getElementById("progress-fill");
const storyboardGrid = document.getElementById("storyboard-grid");
const analysisSummary = document.getElementById("analysis-summary");
const visualBibleSummary = document.getElementById("visual-bible-summary");
const sceneTrack = document.getElementById("scene-track");
const panelTemplate = document.getElementById("panel-template");
const generateButton = document.getElementById("generate-button");
const regenerateBoardButton = document.getElementById("regenerate-board-button");
const styleSelect = document.getElementById("style-name");
const styleDescription = document.getElementById("style-description");

let activeStoryboardId = null;
let activeEventSource = null;
let activeNarrative = "";

function setStatus(message) {
    statusBar.textContent = message;
}

function resetProgress(total = 0) {
    progressCount.textContent = `0 / ${total} panels`;
    progressLatest.textContent = total ? "Waiting for generation" : "Idle";
    progressFill.style.width = "0%";
}

function updateProgress(completed, total, latestPanel) {
    progressCount.textContent = `${completed} / ${total} panels`;
    progressLatest.textContent = latestPanel ? `Latest reviewed panel: ${latestPanel}` : "Generating";
    progressFill.style.width = total ? `${(completed / total) * 100}%` : "0%";
}

function clearBoard() {
    storyboardGrid.innerHTML = "";
    sceneTrack.innerHTML = '<div class="empty-state">Scene planning will appear here.</div>';
}

function renderAnalysis(payload) {
    const analysis = payload.analysis;
    const scenes = payload.scenes;
    const visualBible = payload.visual_bible;

    analysisSummary.innerHTML = `
        <ul class="summary-list">
            <li><strong>Setup:</strong> ${analysis.arc.setup}</li>
            <li><strong>Problem:</strong> ${analysis.arc.problem}</li>
            <li><strong>Solution:</strong> ${analysis.arc.solution}</li>
            <li><strong>Outcome:</strong> ${analysis.arc.outcome}</li>
            <li><strong>Business meaning:</strong> ${analysis.business_meaning}</li>
            <li><strong>Sales proof:</strong> ${analysis.sales_proof}</li>
        </ul>
        <ul class="summary-inline">
            ${(analysis.named_entities || []).slice(0, 8).map((item) => `<li>${item}</li>`).join("")}
        </ul>
    `;

    visualBibleSummary.innerHTML = `
        <ul class="summary-list">
            <li><strong>Style lock:</strong> ${visualBible.style_lock}</li>
            <li><strong>Setting grammar:</strong> ${visualBible.setting_grammar}</li>
            <li><strong>Palette:</strong> ${visualBible.palette}</li>
            <li><strong>Framing rules:</strong> ${visualBible.framing_rules}</li>
        </ul>
        <ul class="summary-inline">
            ${(visualBible.recurring_objects || []).map((item) => `<li>${item}</li>`).join("")}
        </ul>
        <ul class="summary-list">
            ${(visualBible.character_memory || []).map((item) => `<li>${item}</li>`).join("")}
        </ul>
    `;

    sceneTrack.innerHTML = scenes.map((scene) => `
        <article class="scene-card">
            <p class="scene-badge">${scene.beat}</p>
            <h3>Scene ${scene.index}</h3>
            <p class="scene-summary">${scene.summary}</p>
            <p class="scene-detail"><strong>Action:</strong> ${scene.action_focus}</p>
            <p class="scene-detail"><strong>Setting:</strong> ${scene.setting}</p>
            <p class="scene-detail"><strong>Character state:</strong> ${scene.character_state}</p>
            <p class="scene-detail"><strong>Business state:</strong> ${scene.business_state}</p>
        </article>
    `).join("");

    resetProgress(scenes.length);
}

function createChip(text) {
    const chip = document.createElement("span");
    chip.className = "panel-chip";
    chip.textContent = text;
    return chip;
}

function createPanelElement(panel) {
    const node = panelTemplate.content.firstElementChild.cloneNode(true);
    node.dataset.panelNumber = String(panel.panel_number);
    node.querySelector(".panel-image").src = panel.image_url;
    node.querySelector(".panel-image").alt = panel.caption;
    node.querySelector(".panel-badge").textContent = `${panel.beat} panel ${panel.panel_number}`;
    node.querySelector(".panel-caption").textContent = panel.caption;
    node.querySelector(".prompt-text").textContent = panel.engineered_prompt;

    const chips = node.querySelector(".panel-chips");
    chips.appendChild(createChip(panel.style_name));
    chips.appendChild(createChip(panel.provider));
    chips.appendChild(createChip(`review ${panel.review_score.toFixed(2)}`));
    if (panel.repaired) {
        chips.appendChild(createChip(`repaired in ${panel.review_attempts} attempts`));
    }

    const notes = panel.review_notes && panel.review_notes.length
        ? panel.review_notes.join(" | ")
        : "Passed review without repair notes.";
    node.querySelector(".panel-meta").textContent = notes;
    node.querySelector(".regenerate-button").addEventListener("click", () => regeneratePanel(panel.panel_number));
    return node;
}

function upsertPanel(panel) {
    const existing = storyboardGrid.querySelector(`[data-panel-number="${panel.panel_number}"]`);
    const nextNode = createPanelElement(panel);
    if (existing) {
        existing.replaceWith(nextNode);
        return;
    }

    const siblings = [...storyboardGrid.children];
    const insertionPoint = siblings.find((child) => Number(child.dataset.panelNumber) > panel.panel_number);
    if (insertionPoint) {
        storyboardGrid.insertBefore(nextNode, insertionPoint);
    } else {
        storyboardGrid.appendChild(nextNode);
    }
}

async function regeneratePanel(panelNumber) {
    if (!activeStoryboardId) {
        return;
    }
    setStatus(`Regenerating panel ${panelNumber}...`);
    const response = await fetch(`/api/storyboards/${activeStoryboardId}/panels/${panelNumber}/regenerate`, {
        method: "POST"
    });
    if (!response.ok) {
        setStatus(`Failed to regenerate panel ${panelNumber}.`);
        return;
    }
    const panel = await response.json();
    upsertPanel(panel);
    setStatus(`Panel ${panelNumber} regenerated.`);
}

async function regenerateBoard() {
    if (!activeStoryboardId) {
        return;
    }
    setStatus("Restyling storyboard...");
    const response = await fetch(`/api/storyboards/${activeStoryboardId}/restyle`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ style_name: styleSelect.value })
    });
    if (!response.ok) {
        setStatus("Failed to restyle storyboard.");
        return;
    }
    const data = await response.json();
    activeStoryboardId = data.storyboard_id;
    clearBoard();
    openStream(activeStoryboardId);
}

function openStream(storyboardId) {
    if (activeEventSource) {
        activeEventSource.close();
    }
    activeEventSource = new EventSource(`/api/storyboards/${storyboardId}/stream`);

    activeEventSource.addEventListener("analysis", (event) => {
        const payload = JSON.parse(event.data);
        renderAnalysis(payload);
        setStatus("Storyboard plan locked. Generating and reviewing panels...");
    });

    activeEventSource.addEventListener("progress", (event) => {
        const payload = JSON.parse(event.data);
        updateProgress(payload.completed, payload.total, payload.latest_panel);
    });

    activeEventSource.addEventListener("panel", (event) => {
        const panel = JSON.parse(event.data);
        upsertPanel(panel);
        setStatus(`Panel ${panel.panel_number} passed review and was added to the storyboard.`);
    });

    activeEventSource.addEventListener("complete", () => {
        setStatus("Storyboard complete.");
        generateButton.disabled = false;
        regenerateBoardButton.disabled = false;
        activeEventSource.close();
    });

    activeEventSource.addEventListener("failure", (event) => {
        try {
            const payload = JSON.parse(event.data);
            setStatus(payload.message || "An error occurred while generating the storyboard.");
        } catch (error) {
            setStatus("An error occurred while generating the storyboard.");
        }
        generateButton.disabled = false;
        regenerateBoardButton.disabled = false;
        activeEventSource.close();
    });

    activeEventSource.onerror = () => {
        generateButton.disabled = false;
        regenerateBoardButton.disabled = false;
    };
}

function updateStyleDescription() {
    const style = bootstrap.styles[styleSelect.value];
    styleDescription.textContent = style ? style.description : "";
}

form.addEventListener("submit", async (event) => {
    event.preventDefault();
    generateButton.disabled = true;
    regenerateBoardButton.disabled = true;
    clearBoard();
    analysisSummary.textContent = "Analyzing narrative...";
    visualBibleSummary.textContent = "Building visual continuity rules...";
    activeNarrative = document.getElementById("story-input").value;
    setStatus("Preparing storyboard...");

    const response = await fetch("/api/storyboards", {
        method: "POST",
        headers: {
            "Content-Type": "application/json"
        },
        body: JSON.stringify({
            text: activeNarrative,
            style_name: styleSelect.value
        })
    });

    if (!response.ok) {
        const error = await response.text();
        setStatus(`Unable to start storyboard generation. ${error}`);
        generateButton.disabled = false;
        regenerateBoardButton.disabled = false;
        return;
    }

    const data = await response.json();
    activeStoryboardId = data.storyboard_id;
    openStream(activeStoryboardId);
});

regenerateBoardButton.addEventListener("click", regenerateBoard);
styleSelect.addEventListener("change", updateStyleDescription);
updateStyleDescription();
resetProgress();
