import { Link } from "react-router-dom";

// The home page: a title and a link to the webcam page.
function Landing() {
  return (
    <div className="relative flex h-dvh w-screen flex-col overflow-hidden text-[#333]">

      <header className="relative z-10 flex items-center justify-between px-6 pt-[max(1.5rem,env(safe-area-inset-top))] sm:px-10">
        <span className="text-lg font-extrabold tracking-tight">
          ABM<span className="text-blue-600">8922</span>
        </span>
        <span className="rounded-full border px-3 py-1 text-xs text-[#333]">
          ASL recognition
        </span>
      </header>

      <main className="relative z-10 flex flex-1 flex-col items-center justify-center gap-8 px-6 text-center">
        <div className="flex flex-col w-full gap-4 items-center justify-center">
          <div>
            <h1 className="text-4xl font-bold leading-tight tracking-tight sm:text-6xl">
              Sign Letter Recognition
            </h1>
            <p>A Web-based Prototype for capturing and recognizing hand sign.</p>
          </div>
          <Link
            to="/webcam"
            className="group inline-flex items-center gap-2 bg-blue-600 text-white px-5 py-2 rounded-full font-extrabold shadow-sm"
          >
            Start signing
            <span
              aria-hidden="true"
              className="transition-transform group-hover:translate-x-1"
            >
              →
            </span>
          </Link>
          <div className="flex item w-1/2">
            <img src="macbook.png" width={"100%"} alt="" />
          </div>
        </div>
      </main>

      <footer className="relative z-10 px-6 pb-[max(1.5rem,env(safe-area-inset-bottom))] text-center text-xs text-[#333]">
        Camera access required · Frames are only sent when you press capture
      </footer>
    </div>
  );
}

export default Landing;
