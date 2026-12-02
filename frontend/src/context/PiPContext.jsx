import React, { useState } from "react";

import { PiPContext } from "./pip";

export function PiPProvider({ children }) {
  const [pipCamera, setPipCamera] = useState(null);

  const openPip = (camera) => {
    setPipCamera(camera);
  };

  const closePip = () => {
    setPipCamera(null);
  };

  const togglePip = (camera) => {
    if (pipCamera && pipCamera.id === camera.id) {
      setPipCamera(null);
    } else {
      setPipCamera(camera);
    }
  };

  return (
    <PiPContext.Provider
      value={{
        pipCamera,
        isPipActive: !!pipCamera,
        openPip,
        closePip,
        togglePip,
      }}
    >
      {children}
    </PiPContext.Provider>
  );
}
