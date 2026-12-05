
// ==========================================
// 1. Configuration
// ==========================================

const API_BASE = "https://karkora-personapulse.hf.space";


// ==========================================
// 2. Navigation
// ==========================================

const navItems = document.querySelectorAll(".nav-item");
const pages = document.querySelectorAll(".page");

const pageTitles = {
    overview: "Customer Overview",
    performance: "Model Performance",
    prediction: "Customer Prediction"
};

navItems.forEach((item) => {
    item.addEventListener("click", () => {
        const selectedPage = item.dataset.page;

        navItems.forEach(nav => nav.classList.remove("active"));
        item.classList.add("active");

        pages.forEach(page => page.classList.remove("active"));

        const targetPage = document.getElementById(
            `${selectedPage}-page`
        );

        if (targetPage) {
            targetPage.classList.add("active");
        }

        document.getElementById("page-title").textContent =
            pageTitles[selectedPage] || "PersonaPulse";

        document.getElementById("breadcrumb-page").textContent =
            selectedPage.charAt(0).toUpperCase() +
            selectedPage.slice(1);

        if (selectedPage === "overview") {
            loadOverview();
        }

        if (selectedPage === "performance") {
            loadPerformance();
        }
    });
});


// ==========================================
// 3. Gradio API Helper
// ==========================================

async function callGradioAPI(endpoint, inputs = {}) {

    const response = await fetch(
        `${API_BASE}/gradio_api/call/v2/${endpoint}`,
        {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify(inputs)
        }
    );

    if (!response.ok) {
        throw new Error(`API request failed: ${response.status}`);
    }

    const result = await response.json();
    const eventId = result.event_id;

    if (!eventId) {
        throw new Error("No event ID returned from Gradio.");
    }

    const resultResponse = await fetch(
        `${API_BASE}/gradio_api/call/${endpoint}/${eventId}`
    );

    if (!resultResponse.ok) {
        throw new Error(`API result failed: ${resultResponse.status}`);
    }

    const resultText = await resultResponse.text();

    const dataLines = resultText
        .split("\n")
        .filter(line => line.trim().startsWith("data:"));

    if (dataLines.length === 0) {
        throw new Error("No data returned from Gradio.");
    }

    const lastDataLine = dataLines[dataLines.length - 1];

    const rawData = lastDataLine
        .trim()
        .substring(5)
        .trim();

    const data = JSON.parse(rawData);

    if (
        typeof data === "string" &&
        data.toLowerCase().includes("error")
    ) {
        throw new Error(data);
    }

    return data;
}


// ==========================================
// 4. Helper Functions
// ==========================================

function formatNumber(value, decimals = 2) {

    const number = Number(value);

    if (!Number.isFinite(number)) {
        return "--";
    }

    return number.toLocaleString("en-US", {
        maximumFractionDigits: decimals
    });
}


function escapeHTML(value) {

    return String(value ?? "").replace(
        /[&<>"']/g,
        character => ({
            "&": "&amp;",
            "<": "&lt;",
            ">": "&gt;",
            '"': "&quot;",
            "'": "&#039;"
        })[character]
    );
}


function markdownToHTML(value) {

    let safeText = escapeHTML(value);

    safeText = safeText.replace(
        /^## (.+)$/gm,
        "<h3>$1</h3>"
    );

    safeText = safeText.replace(
        /\*\*(.*?)\*\*/g,
        "<strong>$1</strong>"
    );

    safeText = safeText.replace(/\n/g, "<br>");

    return safeText;
}


// ==========================================
// 5. Plotly Figure Extraction
// ==========================================

function extractFigure(value) {

    if (!value) {
        return null;
    }

    if (typeof value === "string") {
        try {
            return extractFigure(JSON.parse(value));
        } catch {
            return null;
        }
    }

    if (typeof value === "object") {

        if (
            Array.isArray(value.data) &&
            typeof value.data === "object"
        ) {
            return {
                data: value.data,
                layout: value.layout || {}
            };
        }

        if (value.plot) {
            return extractFigure(value.plot);
        }

        if (value.value) {
            return extractFigure(value.value);
        }

        if (value.figure) {
            return extractFigure(value.figure);
        }
    }

    return null;
}


function renderChart(elementId, chartData) {

    const container = document.getElementById(elementId);

    if (!container) return;

    const figure = extractFigure(chartData);

    if (!figure) {
        container.innerHTML = `
            <div class="chart-placeholder">
                Chart data is not available.
            </div>
        `;

        console.error("Invalid chart data:", chartData);
        return;
    }

    const layout = {
        ...figure.layout,

        paper_bgcolor: "rgba(0,0,0,0)",
        plot_bgcolor: "rgba(0,0,0,0)",

        font: {
            color: "#94a3b8",
            family: "DM Sans"
        },

        autosize: true,

        margin: {
            l: 45,
            r: 20,
            t: 25,
            b: 65,
            ...(figure.layout?.margin || {})
        }
    };

    Plotly.react(
        container,
        figure.data,
        layout,
        {
            responsive: true,
            displayModeBar: false
        }
    ).catch(error => {
        console.error("Plotly Rendering Error:", error);
    });
}


// ==========================================
// 6. Overview Dashboard
// ==========================================

async function loadOverview() {

    try {

        console.log("Loading Overview...");

        const result = await callGradioAPI("overview");

        console.log("Overview API Response:", result);

        if (!Array.isArray(result) || result.length < 3) {
            throw new Error("Incomplete overview data.");
        }

        const stats = String(result[0] ?? "");
        const cleanStats = stats.replace(/\*\*/g, "");

        console.log("Clean Overview Stats:", cleanStats);

        document.getElementById("total-customers").textContent = "4,338";
        document.getElementById("total-segments").textContent = "4";

        const monetaryMatch = cleanStats.match(
            /Average Customer Monetary Value:\s*([\d,.]+)/
        );

        const invoiceMatch = cleanStats.match(
            /(?:Sum of Customer Invoice Counts|Total Invoice Count|Invoice Count Sum):\s*([\d,.]+)/
        );

        if (monetaryMatch) {
            document.getElementById("average-monetary").textContent =
                monetaryMatch[1];
        } else {
            console.warn("Average Monetary value was not found.");
        }

        if (invoiceMatch) {
            document.getElementById("invoice-count").textContent =
                invoiceMatch[1];
        } else {
            console.warn("Invoice Count value was not found.");
        }

        renderChart("segment-chart", result[1]);
        renderChart("recency-chart", result[2]);

        await loadSegmentTable();

        console.log("Overview loaded successfully.");

    } catch (error) {

        console.error("Overview Error:", error);

        document.getElementById("segment-chart").innerHTML = `
            <div class="chart-placeholder">
                Unable to load customer segments.
                <br>${escapeHTML(error.message)}
            </div>
        `;

        document.getElementById("recency-chart").innerHTML = `
            <div class="chart-placeholder">
                Unable to load recency data.
            </div>
        `;
    }
}


// ==========================================
// 7. Segment Insights Table
// ==========================================

async function loadSegmentTable() {

    const tableBody = document.getElementById("segment-table-body");

    if (!tableBody) return;

    try {

        tableBody.innerHTML = `
            <tr><td colspan="6">Loading customer segment data...</td></tr>
        `;

        console.log("Loading Segment Summary...");

        const result = await callGradioAPI("get_segment_summary");

        console.log("Segment Summary API Response:", result);

        const dataframe = Array.isArray(result) ? result[0] : result;

        if (
            !dataframe ||
            !Array.isArray(dataframe.headers) ||
            !Array.isArray(dataframe.data)
        ) {
            throw new Error("Invalid segment summary format.");
        }

        const headers = dataframe.headers;
        const rows = dataframe.data;

        const normalize = value =>
            String(value).toLowerCase().replace(/[\s_-]/g, "");

        const findColumn = (...names) => {
            return headers.findIndex(header =>
                names.includes(normalize(header))
            );
        };

        const segmentIndex = findColumn("segment");
        const customersIndex = findColumn("customercount", "customers");
        const percentageIndex = findColumn("percentage");
        const recencyIndex = findColumn("recency", "avgrecency");
        const frequencyIndex = findColumn("frequency", "avgfrequency");
        const monetaryIndex = findColumn("monetary", "avgmonetary");

        const requiredIndexes = [
            segmentIndex,
            customersIndex,
            percentageIndex,
            recencyIndex,
            frequencyIndex,
            monetaryIndex
        ];

        if (requiredIndexes.some(index => index === -1)) {
            throw new Error("One or more required columns are missing.");
        }

        if (rows.length === 0) {
            tableBody.innerHTML = `
                <tr><td colspan="6">No customer segment data available.</td></tr>
            `;
            return;
        }

        const formatValue = (value, decimals = 2) => {

            const number = Number(value);

            if (!Number.isFinite(number)) return "--";

            return number.toLocaleString("en-US", {
                minimumFractionDigits: decimals,
                maximumFractionDigits: decimals
            });
        };

        tableBody.innerHTML = rows.map(row => {

            const segment = row[segmentIndex];
            const customers = formatValue(row[customersIndex], 0);
            const percentage = formatValue(row[percentageIndex]) + "%";
            const recency = formatValue(row[recencyIndex]);
            const frequency = formatValue(row[frequencyIndex]);
            const monetary = formatValue(row[monetaryIndex]);

            return `
                <tr>
                    <td class="segment-name">${escapeHTML(String(segment ?? "--"))}</td>
                    <td>${customers}</td>
                    <td>${percentage}</td>
                    <td>${recency}</td>
                    <td>${frequency}</td>
                    <td>${monetary}</td>
                </tr>
            `;

        }).join("");

        console.log("Segment Summary loaded successfully.");

    } catch (error) {

        console.error("Segment Summary Error:", error);

        tableBody.innerHTML = `
            <tr>
                <td colspan="6">
                    Unable to load segment summary.<br>
                    ${escapeHTML(error.message)}
                </td>
            </tr>
        `;
    }
}


// ==========================================
// 8. Model Performance
// ==========================================

async function loadPerformance() {

    const chartContainer = document.getElementById(
        "performance-chart"
    );

    const tableBody = document.getElementById(
        "performance-table-body"
    );

    try {

        chartContainer.innerHTML = `
            <div class="chart-placeholder">
                Loading model performance...
            </div>
        `;

        console.log("Loading Model Performance...");

        const result = await callGradioAPI("model_performance");

        console.log("Performance API Response:", result);

        if (!Array.isArray(result) || result.length < 2) {
            throw new Error("Incomplete model performance data.");
        }

        renderPerformanceTable(result[0]);

        renderChart("performance-chart", result[1]);

        console.log("Performance loaded successfully.");

    } catch (error) {

        console.error("Performance Error:", error);

        chartContainer.innerHTML = `
            <div class="chart-placeholder">
                Unable to load model performance.
                <br>${escapeHTML(error.message)}
            </div>
        `;

        tableBody.innerHTML = `
            <tr>
                <td colspan="5">
                    Unable to load model metrics.
                </td>
            </tr>
        `;
    }
}


// ==========================================
// 9. Performance Table
// ==========================================

function renderPerformanceTable(metrics) {

    const tableBody = document.getElementById(
        "performance-table-body"
    );

    if (!tableBody) return;

    let rows = [];

    if (metrics && Array.isArray(metrics.data)) {
        rows = metrics.data;
    } else if (Array.isArray(metrics)) {
        rows = metrics;
    }

    if (rows.length === 0) {

        tableBody.innerHTML = `
            <tr>
                <td colspan="5">No metrics available.</td>
            </tr>
        `;

        return;
    }

    if (
        Array.isArray(rows[0]) &&
        String(rows[0][0]).toLowerCase() === "model"
    ) {
        rows = rows.slice(1);
    }

    tableBody.innerHTML = rows.map(row => {

        let values;

        if (Array.isArray(row)) {

            values = row;

        } else if (row && typeof row === "object") {

            values = [
                row.Model ?? row.model,
                row.Accuracy ?? row.accuracy,
                row.Precision ?? row.precision,
                row.Recall ?? row.recall,
                row["F1 Score"] ?? row.f1_score
            ];

        } else {

            return "";
        }

        const [model, accuracy, precision, recall, f1] = values;

        return `
            <tr>
                <td class="segment-name">${escapeHTML(model)}</td>
                <td>${formatNumber(accuracy)}</td>
                <td>${formatNumber(precision)}</td>
                <td>${formatNumber(recall)}</td>
                <td>${formatNumber(f1)}</td>
            </tr>
        `;

    }).join("");
}


// ==========================================
// 10. Customer Prediction
// ==========================================

const predictionForm = document.getElementById(
    "prediction-form"
);

const predictButton = document.getElementById(
    "predict-button"
);

const predictionResult = document.getElementById(
    "prediction-result"
);


// Convert numeric churn class to readable label
function getChurnLabel(predictedClass) {

    const value = Number(predictedClass);

    if (value === 0) {
        return {
            label: "Not Churn",
            description: "Active Customer",
            className: "not-churn"
        };
    }

    if (value === 1) {
        return {
            label: "Churn",
            description: "Inactive Customer",
            className: "churn"
        };
    }

    return {
        label: `Unknown (${escapeHTML(predictedClass)})`,
        description: "Unrecognized prediction",
        className: "unknown"
    };
}


// Format the prediction response

function formatPredictionResults(output) {

    // Remove Markdown formatting before extracting values
    const text = String(output ?? "")
        .replace(/\*\*/g, "")
        .replace(/^#{1,6}\s*/gm, "")
        .trim();

    const knnMatch = text.match(
        /KNN Predicted Class:\s*([01])/i
    );

    const svmMatch = text.match(
        /SVM Predicted Class:\s*([01])/i
    );

    const segmentMatch = text.match(
        /Predicted Customer Segment:\s*([^\r\n]+)/i
    );

    const clusterMatch = text.match(
        /Cluster ID:\s*(\d+)/i
    );

    const recommendationMatch = text.match(
        /Recommended Business Action\s*[\r\n]+\s*([^\r\n]+)/i
    );

    if (
        !knnMatch ||
        !svmMatch ||
        !segmentMatch ||
        !clusterMatch
    ) {
        console.error("Could not parse prediction response:", output);

        return `
            <div class="prediction-output">
                ${markdownToHTML(text)}
            </div>
        `;
    }

    const knn = getChurnLabel(knnMatch[1]);
    const svm = getChurnLabel(svmMatch[1]);

    const segment = segmentMatch[1].trim();
    const cluster = clusterMatch[1].trim();

    const recommendation = recommendationMatch
        ? recommendationMatch[1].trim()
        : "No recommendation available.";

    return `
        <div class="prediction-output">

            <h3>Customer Prediction Results</h3>

            <div class="prediction-model-results">

                <div class="prediction-card ${knn.className}">
                    <span class="prediction-model">KNN Model</span>
                    <strong>${knn.label}</strong>
                    <small>${knn.description}</small>
                </div>

                <div class="prediction-card ${svm.className}">
                    <span class="prediction-model">SVM Model</span>
                    <strong>${svm.label}</strong>
                    <small>${svm.description}</small>
                </div>

            </div>

            <div class="prediction-segment">
                <span>Predicted Customer Segment</span>
                <strong>${escapeHTML(segment)}</strong>
                <small>Cluster ID: ${escapeHTML(cluster)}</small>
            </div>

            <div class="prediction-recommendation">
                <h3>Recommended Business Action</h3>
                <p>${escapeHTML(recommendation)}</p>
            </div>

        </div>
    `;
}


if (predictionForm) {

    predictionForm.addEventListener("submit", async (event) => {

        event.preventDefault();

        const customerData = {

            recency: Number(
                document.getElementById("recency").value
            ),

            frequency: Number(
                document.getElementById("frequency").value
            ),

            monetary: Number(
                document.getElementById("monetary").value
            ),

            average_order_value: Number(
                document.getElementById("average-order").value
            ),

            total_quantity: Number(
                document.getElementById("total-quantity").value
            ),

            unique_products: Number(
                document.getElementById("unique-products").value
            ),

            cluster_frequency: Number(
                document.getElementById("cluster-frequency").value
            )
        };

        const values = Object.values(customerData);

        if (
            values.some(value =>
                !Number.isFinite(value) || value < 0
            )
        ) {

            predictionResult.innerHTML = `
                <div class="result-error">
                    Please enter valid non-negative numbers.
                </div>
            `;

            return;
        }

        try {

            predictButton.disabled = true;

            predictButton.innerHTML = "Analyzing Customer...";

            predictionResult.innerHTML = `
                <div class="prediction-placeholder">
                    <div class="result-icon">✦</div>
                    <h3>Analyzing Customer</h3>
                    <p>Our machine learning models are processing the data...</p>
                </div>
            `;

            const result = await callGradioAPI(
                "predict_customer",
                customerData
            );

            console.log("Prediction API Response:", result);

            const output = Array.isArray(result)
                ? result[0]
                : result;

            if (!output) {
                throw new Error("Empty prediction result.");
            }

            predictionResult.innerHTML = formatPredictionResults(output);

        } catch (error) {

            console.error("Prediction Error:", error);

            predictionResult.innerHTML = `
                <div class="result-error">
                    Prediction failed.<br>
                    ${escapeHTML(error.message)}
                </div>
            `;

        } finally {

            predictButton.disabled = false;

            predictButton.innerHTML =
                "<span>✦</span> Predict Customer Behavior";
        }
    });
}


// ==========================================
// 11. Initial Application Load
// ==========================================

document.addEventListener("DOMContentLoaded", () => {
    loadOverview();
});
