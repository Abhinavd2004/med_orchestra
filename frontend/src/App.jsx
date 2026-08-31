import { useState } from "react";
import CaseSubmission from "./pages/CaseSubmission.jsx";
import Processing from "./pages/Processing.jsx";
import Report from "./pages/Report.jsx";
import Review from "./pages/Review.jsx";
import { submitCase, submitReview } from "./services/api.js";

// Basic state-based routing (no react-router-dom): four screens,
// switched by a single `screen` value. All app state lives in React
// state here -- nothing is persisted to localStorage/sessionStorage.
const MIN_PROCESSING_MS = 1200; // avoid an instant, jarring flash-through
const OPTIMIZER_FRAME_MS = 1400; // time to let the optimizer message be read

export default function App() {
  const [screen, setScreen] = useState("submission");
  const [report, setReport] = useState(null);
  const [error, setError] = useState(null);

  async function handleSubmit(formData) {
    setError(null);
    setScreen("processing");
    const startedAt = Date.now();

    try {
      const data = await submitCase(formData);
      const elapsed = Date.now() - startedAt;
      const wait = Math.max(0, MIN_PROCESSING_MS - elapsed);

      window.setTimeout(() => {
        setReport(data);
        // The review screen is reachable automatically when the backend
        // says review is required, or manually later via the Report
        // screen's "Review Case" button.
        const nextScreen = data.review_required ? "review" : "report";

        if (data.optimizer_iterations > 0) {
          // Let Processing show the "adaptive optimizer" line for a
          // beat (it renders this itself once `report` is set) before
          // moving on.
          window.setTimeout(() => setScreen(nextScreen), OPTIMIZER_FRAME_MS);
        } else {
          setScreen(nextScreen);
        }
      }, wait);
    } catch (err) {
      setError(err.message || "Something went wrong while analyzing this case.");
    }
  }

  function handleBackFromError() {
    setError(null);
    setScreen("submission");
  }

  function handleNewCase() {
    setReport(null);
    setError(null);
    setScreen("submission");
  }

  function handleReview(review) {
    return submitReview(report.case_id, review);
  }

  return (
    <div className="min-h-screen">
      {screen === "submission" && <CaseSubmission onSubmit={handleSubmit} />}
      {screen === "processing" && (
        <Processing error={error} onBack={handleBackFromError} report={report} />
      )}
      {screen === "report" && report && (
        <Report report={report} onNewCase={handleNewCase} onReviewCase={() => setScreen("review")} />
      )}
      {screen === "review" && report && (
        <Review report={report} onSubmitReview={handleReview} onBack={() => setScreen("report")} />
      )}
    </div>
  );
}
