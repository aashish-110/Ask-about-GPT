const form = document.querySelector("#question-form");
const questionInput = document.querySelector("#question");
const submitButton = document.querySelector("#submit-button");
const answerCard = document.querySelector("#answer-card");
const answerText = document.querySelector("#answer-text");
const sourceText = document.querySelector("#source-text");

document.querySelectorAll(".suggestion").forEach((button) => {
  button.addEventListener("click", () => {
    questionInput.value = button.textContent.trim();
    questionInput.focus();
  });
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const question = questionInput.value.trim();
  if (!question) return;

  answerCard.hidden = false;
  answerText.classList.remove("error");
  answerText.textContent = "Searching the handbook and preparing an answer…";
  sourceText.textContent = "";
  submitButton.disabled = true;

  try {
    const response = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });
    const result = await response.json();

    if (!response.ok) {
      throw new Error(result.detail || "The request could not be completed.");
    }

    answerText.textContent = result.answer || "The answer service returned no response.";
    sourceText.textContent = result.source || "";
  } catch (error) {
    answerText.classList.add("error");
    answerText.textContent = error.message || "Something went wrong. Please try again.";
  } finally {
    submitButton.disabled = false;
  }
});
